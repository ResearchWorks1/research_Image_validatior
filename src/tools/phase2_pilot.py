"""Phase-2 pilot: build + validate the manifest on the locally fetched real subset.

    .venv\\Scripts\\python.exe tools\\phase2_pilot.py --splits testing training [--opensdi data/opensdi_sample/manifest.jsonl]

Steps: TGIF pairing/validation (+ observed change maps) -> authentic rows (deduped)
-> matched non-AI edits (Telea / NS / copy-move / splice) -> optional OpenSDI rows
-> leakage checks (splits, external id sets, exact duplicates) -> shortcut analysis
(as stored, and on the size-matched training composition) -> loader smoke test
-> storage / runtime measurement -> manifest + report.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from ai_detection_module.data import tgif, nonai, registry, shortcuts, loader   # noqa: E402
from ai_detection_module import labels as L                                       # noqa: E402

DATA = os.path.join(ROOT, "data")
TGIF_ROOT = os.path.join(DATA, "tgif")
DERIVED = os.path.join(DATA, "tgif_derived")
REPORTS = os.path.join(ROOT, "reports")


def rel(p):
    return os.path.relpath(p, DATA).replace("\\", "/")


def make_nonai(rows, split, timing):
    """One matched non-AI edit per accepted P row (same original, size, mask)."""
    P = [r for r in rows if r["image_class"] == "P" and r["split"] == split]
    origs = sorted({r["orig_path"] for r in P})
    group_of = {r["orig_path"]: r["group_id"] for r in P}
    out, fails = [], []
    assigned = nonai.assign_methods(P)
    for k, r in enumerate(P):
        meth = assigned[r["sample_id"]]
        o = np.asarray(Image.open(os.path.join(DATA, r["orig_path"])).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(DATA, r["mask_path"])).convert("L"))
        seed = int.from_bytes(r["sample_id"].encode()[-8:].ljust(8, b"0"), "little") % (2 ** 32)
        donor, donor_group = None, None
        if meth == "splice":                          # deterministic donor: another source photo, same split
            cands = [p for p in origs if group_of[p] != r["group_id"]]
            dp = cands[seed % len(cands)]
            donor = np.asarray(Image.open(os.path.join(DATA, dp)).convert("RGB")); donor_group = group_of[dp]
        t0 = time.time()
        try:
            e, src = nonai.make_edit(meth, o, m, seed, donor)
        except ValueError as ex:
            fails.append({"matched_to": r["sample_id"], "method": meth, "reason": str(ex)}); continue
        timing[meth].append(time.time() - t0)
        stem = os.path.basename(r["image_path"])[:-4]
        p = os.path.join(DERIVED, "nonai", split, r["category"], f"{stem}__{meth}.png")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.fromarray(e).save(p)
        donor_mask_path = None
        if src is not None:
            donor_mask_path = p[:-4] + "__source_mask.png"; Image.fromarray(src).save(donor_mask_path)
        diff = np.abs(e.astype(int) - o.astype(int)).max(2)
        hard = m >= 128; core_out = (m <= 16)
        out.append({"dataset": "tgif", "derived_by": "aawf_nonai_v1", "split": split, "category": r["category"], "variant": f"nonai:{meth}",
                    "image_class": "N", "edit_kind": "non_ai", "edit_family": "classical_inpainting" if meth in ("telea", "ns") else meth,
                    "method": f"nonai:{meth}", "generator": "none", "splice_mode": "spliced",
                    "coco_id": r["coco_id"], "group_id": r["group_id"], "mask_type": r["mask_type"], "var_id": r["var_id"],
                    "sample_id": f"nonai/{split}/{r['category']}/{stem}__{meth}", "matched_to": r["sample_id"],
                    "image_path": rel(p), "orig_path": r["orig_path"], "mask_path": r["mask_path"], "mask_name": r["mask_name"],
                    "donor_mask_path": rel(donor_mask_path) if donor_mask_path else None, "donor_group": donor_group,
                    "width": e.shape[1], "height": e.shape[0], "format": "PNG", "file_bytes": os.path.getsize(p),
                    "mask_area": float(hard.mean()), "changed_in_mask": float((diff[hard] > 2).mean()),
                    "changed_out_mask": float((diff[core_out] > 2).mean()), "identical_out_mask": float((diff[core_out] == 0).mean()),
                    "pairing_status": "ok", "pairing_note": "generated"})
        if (k + 1) % 50 == 0:
            print(f"\r  non-AI {split}: {k + 1}/{len(P)}", end="", flush=True)
    print(f"\r  non-AI {split}: {len(out)} made, {len(fails)} failed" + " " * 10)
    return out, fails


def load_external_ids():
    ext = {}
    j = json.load(open(os.path.join(REPORTS, "coco_id_sets.json")))
    ext["cocoglide"] = {f"coco:{int(i)}" for i in j["cocoglide_ids"]}
    sus = os.path.join(DATA, "external", "susy_test", "real", "coco")
    if os.path.isdir(sus):
        num = re.compile(r"(\d+)")
        ext["susy_sample_coco"] = {"coco:%d" % int(num.search(f).group(1)) for f in os.listdir(sus)}
    p = os.path.join(REPORTS, "opensdi_train_ids.json")
    if os.path.exists(p):
        for k, v in json.load(open(p))["opensdi_train_ids"].items():
            if k.startswith("entire"):
                ext[f"opensdi_train_{k.replace('/', '_')}"] = {f"coco:{int(i)}" for i in v}
    return ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["testing"])
    ap.add_argument("--opensdi", default=None, help="manifest.jsonl of an OpenSDI sample (rows already formatted)")
    ap.add_argument("--no-nonai", action="store_true")
    a = ap.parse_args()
    rep = {"splits": a.splits}
    rows, fails, timing = [], [], defaultdict(list)
    for sp in a.splits:
        t0 = time.time()
        r, f = tgif.build_rows(TGIF_ROOT, sp, DERIVED)
        timing["tgif_pair_validate_per_edited"].append((time.time() - t0) / max(1, sum(1 for x in r + f if x["image_class"] == "P")))
        rows += r; fails += f
    n_auth_before = sum(1 for r in rows if r["image_class"] == "A")
    for r in rows:
        r["pixel_md5"] = registry.pixel_md5(os.path.join(DATA, r["image_path"]))
    rows, dropped_auth = registry.dedupe_authentic(rows)
    if not a.no_nonai:
        for sp in a.splits:
            n, nf = make_nonai(rows, sp, timing)
            for x in n:
                x["pixel_md5"] = registry.pixel_md5(os.path.join(DATA, x["image_path"]))
            rows += n; fails += [{"image_class": "N", "pairing_status": "fail", **x} for x in nf]
    if a.opensdi and os.path.exists(a.opensdi):
        rows += registry.read_manifest(a.opensdi)

    # ---------------- pairing summary
    P = [r for r in rows if r["image_class"] == "P"]
    pf = [f for f in fails if f.get("image_class") == "P"]
    rep["loaded"] = {"tgif_edited_files_seen": len(P) + len(pf), "valid_pairs": len(P), "pairing_failures": len(pf),
                     "authentic_rows_before_dedupe": n_auth_before, "authentic_duplicates_removed": dropped_auth,
                     "total_manifest_rows": len(rows)}
    rep["pairing_failures_by_cause"] = dict(Counter(re.sub(r"[\d.]+", "#", f["pairing_note"]) for f in pf))
    rep["pairing_failure_examples"] = [{k: f.get(k) for k in ("sample_id", "variant", "pairing_note", "diff_mask_auc",
                                       "identical_out_mask", "changed_out_mask", "width", "height")} for f in pf[:12]]
    stats = defaultdict(lambda: defaultdict(list))
    for r in P:
        for k in ("diff_mask_auc", "identical_out_mask", "changed_out_mask", "mask_area", "wrong_category_mask_auc"):
            if r.get(k) is not None:
                stats[r["variant"]][k].append(r[k])
    rep["pair_quality_median"] = {v: {k: round(float(np.median(x)), 4) for k, x in d.items()} | {"n": len(d["diff_mask_auc"])}
                                  for v, d in stats.items()}
    rep["wrong_category_negative_control"] = {
        v: {"n": len(d["wrong_category_mask_auc"]),
            "would_pass_with_wrong_mask": int(sum(1 for x in d["wrong_category_mask_auc"]
                                                  if x >= tgif.THRESH["spliced" if v.endswith("sp") else "regenerated"]["auc"]))}
        for v, d in stats.items() if d["wrong_category_mask_auc"]}
    nonai_rows = [r for r in rows if r["image_class"] == "N"]
    rep["nonai_quality_median"] = {m: {k: round(float(np.median([r[k] for r in nonai_rows if r["method"] == m])), 4)
                                       for k in ("changed_in_mask", "identical_out_mask")}
                                   for m in sorted({r["method"] for r in nonai_rows})}

    # ---------------- distributions
    rep["class_distribution"] = dict(Counter(f"{r['split']}|{r['image_class']}" for r in rows))
    rep["method_distribution"] = dict(Counter(f"{r['split']}|{r['image_class']}|{r['method']}" for r in rows))
    rep["generator_distribution"] = dict(Counter(f"{r['split']}|{r['generator']}" for r in rows if r["image_class"] in "PF"))
    rep["groups"] = {sp: len({r["group_id"] for r in rows if r["split"] == sp}) for sp in a.splits}
    rep["categories"] = {sp: sorted({r["category"] for r in rows if r["split"] == sp and r.get("category")}) for sp in a.splits}

    # ---------------- leakage
    ext = load_external_ids()
    rep["leakage"] = {"groups_in_multiple_splits": registry.split_consistency(rows),
                      "external_overlap": registry.cross_dataset_overlap(rows, ext),
                      "exact_duplicates": registry.exact_duplicates(rows, DATA),
                      "nonai_splice_donor_same_split_other_group": all(
                          r.get("donor_group") is None or r["donor_group"] != r["group_id"] for r in nonai_rows)}
    excl = set().union(*ext.values()) if ext else set()
    rep["leakage"]["training_rows_that_would_be_excluded"] = sum(1 for r in rows if r["split"] == "training" and r["group_id"] in excl)

    # ---------------- shortcuts
    rep["shortcuts_as_stored_all_rows"] = shortcuts.analyze(rows)
    matched = registry.matched_authentic(rows)
    comp = [r for r in rows if r["image_class"] in "NPF" or r["image_path"] in matched]
    rep["shortcuts_training_composition_size_matched"] = shortcuts.analyze(comp)
    rep["training_composition_counts"] = dict(Counter(r["image_class"] for r in comp))

    # ---------------- loader smoke test
    lt = time.time(); n_t = 0; lab_counts = Counter(); tile_classes = Counter()
    smoke = [comp[i] for i in np.random.default_rng(0).permutation(len(comp))[:60]]
    samp = loader.TileSampler(smoke, DATA, loader.LoaderConfig(tiles_per_image=2), seed=0)
    for s in samp.iter_epoch():
        n_t += 1; tile_classes[s["image_class"]] += 1
        lab_counts.update(dict(zip(*np.unique(s["labels"], return_counts=True))))
    tot = sum(lab_counts.values())
    rep["loader_smoke_test"] = {"images": min(60, len(comp)), "tiles": n_t, "seconds": round(time.time() - lt, 2),
                                "ms_per_image": round(1000 * (time.time() - lt) / max(1, min(60, len(comp))), 1),
                                "pixel_label_share": {L.PIXEL_CLASS_NAMES.get(int(k), "ignore"): round(v / tot, 4) for k, v in lab_counts.items()},
                                "tiles_per_image_class": {["A", "N", "P", "F"][k]: v for k, v in tile_classes.items()}}

    # ---------------- storage / runtime
    sizes = defaultdict(list)
    for r in rows:
        sizes[r["method"]].append(r["file_bytes"])
    rep["storage_bytes_median_per_image"] = {k: int(np.median(v)) for k, v in sizes.items()}
    rep["runtime_seconds_median"] = {k: round(float(np.median(v)), 3) for k, v in timing.items()}
    def du(p):
        return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else 0
    rep["disk_used_GB"] = {"tgif_raw": round(du(TGIF_ROOT) / 1e9, 2), "tgif_derived": round(du(DERIVED) / 1e9, 2)}

    out = os.path.join(DATA, "manifests", f"phase2_pilot_{'_'.join(a.splits)}.jsonl")
    registry.write_manifest(rows, out)
    registry.write_manifest(fails, out.replace(".jsonl", "_failures.jsonl")) if fails else None
    rp = os.path.join(REPORTS, f"phase2_pilot_{'_'.join(a.splits)}.json")
    json.dump(rep, open(rp, "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("loaded", "pairing_failures_by_cause", "pair_quality_median",
                                          "wrong_category_negative_control", "nonai_quality_median",
                                          "class_distribution", "generator_distribution", "groups", "leakage",
                                          "training_composition_counts", "loader_smoke_test",
                                          "storage_bytes_median_per_image", "runtime_seconds_median", "disk_used_GB")},
                     indent=1, default=str))
    print("\nSHORTCUTS (as stored, all rows):\n" + shortcuts.format_table(rep["shortcuts_as_stored_all_rows"]))
    print("\nSHORTCUTS (training composition, size-matched authentic):\n" + shortcuts.format_table(rep["shortcuts_training_composition_size_matched"]))
    print("\nwrote", out, "and", rp)


if __name__ == "__main__":
    main()
