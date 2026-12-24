"""Phase 2 run-2 validation: recompute the checks from the imported run (not from the notebook's own summary
where avoidable), compare with run 1, and grade every criterion PASS / FAIL / BLOCKED.

    .venv\Scripts\python.exe tools\validate_phase2_run2.py [--run-dir data/colab_runs/phase2_run2_clean] [--out reports]

Writes <out>/PHASE2_RUN2_VALIDATION.md and <out>/phase2_run2_validation.json. Reads only; changes no data,
labels, splits or thresholds.

Grading rules
  PASS     the documented threshold / invariant holds (source cited per criterion)
  FAIL     it does not hold
  BLOCKED  it cannot be decided: an input is missing, no threshold has been approved, or it waits for a decision
Thresholds come from reports/PHASE2_READINESS_REPORT.md (F gate <= 0.65 canonical/matched probe; LaMa >= 30 dB;
NCC < 0.60 = fclass.NCC_MAX; shortcuts-module flags) or are exact reproducibility/invariant checks against run 1.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import sys
import tarfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "ai_detection_module" / "data" / "resources"
RUN1 = ROOT / "data" / "colab_runs" / "phase2_run1_20261120" / "phase2_work"
KEY_REPORTS = ["phase2_colab_pilot_report", "fclass_report", "shortcuts", "lama_reference_diagnosis", "lama_audit",
               "leakage", "opensdi_report", "opensdi_partial_edit_type", "backup_index"]
F_GATE, LAMA_DB, NCC_MAX = 0.65, 30.0, 0.60
LETTER = {"authentic": "A", "non_ai_manipulated": "N", "partially_ai_modified": "P", "fully_ai_generated": "F"}


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def jsonl(p):
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


class Report:
    def __init__(self):
        self.items = []

    def add(self, cid, area, title, status, evidence, rule):
        assert status in ("PASS", "FAIL", "BLOCKED")
        self.items.append({"id": cid, "area": area, "title": title, "status": status, "evidence": evidence, "rule": rule})
        return status

    def status(self, cid):
        return next(i["status"] for i in self.items if i["id"] == cid)


def ok(cond):
    return "PASS" if cond else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "data" / "colab_runs" / "phase2_run2_clean"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--run1-dir", default=str(RUN1))
    ap.add_argument("--notes", default=None, help="markdown with reviewed findings, inserted after the summary")
    a = ap.parse_args()
    run, work = pathlib.Path(a.run_dir), pathlib.Path(a.run_dir) / "work"
    store = next((p for p in (run / "store").glob("*") if p.is_dir()), None) if (run / "store").exists() else None
    R = Report()
    rec = run / "reconstructed"          # stage K rebuilt on the laptop (tools/rebuild_stage_k.py), used only for missing files
    used_rebuilt = []

    def pick(sub, name):
        p = work / sub / name
        if not p.exists() and (rec / sub / name).exists():
            used_rebuilt.append(f"{sub}/{name}")
            return rec / sub / name
        return p
    rep = {k: jload(pick("reports", f"{k}.json")) for k in KEY_REPORTS}
    pilot = rep["phase2_colab_pilot_report"] or {}
    rows = jsonl(pick("manifests", "phase2_colab_pilot_manifest.jsonl")) or []
    rejects = jsonl(pick("manifests", "rejects_all.jsonl")) or []
    nfail = jsonl(pick("manifests", "nonai_failures.jsonl")) or []
    fallback = jsonl(pick("manifests", "nonai_fallback_set.jsonl")) or []
    frej = jsonl(pick("manifests", "fclass_rejects.jsonl")) or []
    imp = jload(run / "import_record.json", {})
    r1dir = pathlib.Path(a.run1_dir)
    r1 = jload(r1dir / "reports" / "phase2_colab_pilot_report.json", {})
    r1sc = jload(r1dir / "reports" / "shortcuts.json", {})
    ref = jload(RES / "run1_reference.json", {})
    frozen = jload(RES / "frozen_test_split.json", {})
    ext = jload(RES / "external_ids.json", {})
    idx = jload(RES / "opensdi_entire_index.json", {})
    from ai_detection_module import labels as L
    from ai_detection_module.data import policy

    # ---------------- 0. inputs ----------------
    missing_reports = [k for k, v in rep.items() if v is None]
    have_manifest = bool(rows)
    R.add("0.1", "inputs", "Run-2 reports and manifests present", ok(not missing_reports and have_manifest and rejects),
          {"missing_reports": missing_reports, "rebuilt_on_laptop_from_parts": used_rebuilt, "manifest_rows": len(rows), "rejects": len(rejects),
           "nonai_failures": len(nfail), "fallback_rows": len(fallback), "run_id": pilot.get("run_id"),
           "store": pilot.get("store"), "generated": pilot.get("generated")},
          "all 9 key reports + manifests unpacked from work_state.tar")
    if not have_manifest:
        print("manifest missing: cannot validate; import the run first (tools/import_phase2_run.py)")
    tg = [r for r in rows if r.get("dataset") == "tgif"]
    tg_core = [r for r in tg if r.get("edit_family") != "learned_inpainting" and not r.get("fallback_set")]
    acc = {r["sample_id"]: r for r in rows}

    # ---------------- 1. TGIF ----------------
    t = pilot.get("tgif", {})
    cmp = policy.compare_to_run1([r for r in rows if not r.get("fallback_set")], rejects, nfail, ref) if ref else {}
    p_a_md5 = {k: v for k, v in (cmp.get("pixel_md5_differs_by_class") or {}).items() if k in ("P", "A")}
    same_sets = (not cmp.get("accepted_only_now") and not cmp.get("accepted_only_run1") and not cmp.get("rejects_only_now")
                 and not cmp.get("rejects_only_run1"))
    R.add("1.1", "TGIF", "Accepted/rejected TGIF pairs reproduce run 1 exactly",
          ok(have_manifest and same_sets and not p_a_md5 and not cmp.get("validation_path_differs")
             and not cmp.get("image_class_differs")),
          {"edited_seen": [t.get("edited_seen"), g(r1, "tgif", "edited_seen")],
           "valid_pairs": [t.get("valid_pairs"), g(r1, "tgif", "valid_pairs")],
           "valid_by_path": [t.get("valid_by_path"), g(r1, "tgif", "valid_by_path")],
           "rejects": [t.get("rejects"), g(r1, "tgif", "rejects")],
           "rejects_by_stage_criterion": t.get("rejects_by_stage_criterion"),
           "comparison": {k: cmp.get(k) for k in ("common", "accepted_only_now", "accepted_only_run1", "rejects_only_now",
                                                  "rejects_only_run1", "pixel_md5_differs_by_class",
                                                  "validation_path_differs", "image_class_differs")}},
          "exact: same sample ids accepted and rejected, identical P/A pixel MD5s, validation paths and classes ([run 2, run 1])")
    rv_names = set()
    if store and (store / "datasets" / "reviews.manifest.json").exists():
        rv_names = {f"reviews/{k}" for k in jload(store / "datasets" / "reviews.manifest.json", {}).get("files", {})}
    if (work / "reviews").exists():
        rv_names |= {p.relative_to(work).as_posix() for p in (work / "reviews").rglob("*") if p.is_file()}
    incomplete = [r["sample_id"] for r in rejects
                  if not (r.get("primary_reject_reason") or r.get("reject_reason") or r.get("pairing_note"))]
    # review sheets exist for validation-stage rejects; pair_lookup rejects have no original to show (as in run 1)
    sheet_needed_missing = [r["sample_id"] for r in rejects if r.get("reject_stage") == "validation" and not r.get("review_sheet")]
    no_sheet = [r["sample_id"] for r in rejects if r.get("review_sheet") and r["review_sheet"] not in rv_names]
    no_sheet_field = [r["sample_id"] for r in rejects if not r.get("review_sheet")]
    rej_in_acc = [r["sample_id"] for r in rejects if r["sample_id"] in acc]
    R.add("1.2", "TGIF", "Every reject recorded with reason and review sheet; rejects stay quarantined (D3)",
          ok(rejects and not incomplete and not no_sheet and not rej_in_acc and not sheet_needed_missing),
          {"rejects": len(rejects), "without_reason": incomplete[:10], "review_sheet_listed_but_missing": no_sheet[:10],
           "without_review_sheet_field": len(no_sheet_field),
           "validation_rejects_without_sheet": sheet_needed_missing[:10],
           "by_stage": dict(collections.Counter(r.get("reject_stage") for r in rejects)), "reject_ids_also_accepted": rej_in_acc[:10],
           "verdicts": dict(collections.Counter(g(r, "diagnostics", "verdict") for r in rejects))},
          "every reject has a reason; every validation-stage reject has an existing review sheet; no reject id accepted")
    grp = collections.defaultdict(set)
    for r in tg:
        grp[r["group_id"]].add(r["split"])
    multi = {k: sorted(v) for k, v in grp.items() if len(v) > 1}
    by_md5 = collections.defaultdict(list)
    for r in rows:
        if r.get("pixel_md5"):
            by_md5[r["pixel_md5"]].append(r)
    dup = [v for v in by_md5.values() if len(v) > 1]
    dup_split = [v for v in dup if len({r["split"] for r in v}) > 1]
    dup_class = [v for v in dup if len({r["image_class"] for r in v}) > 1]
    donor_same = [r["sample_id"] for r in rows if r.get("donor_group") and r.get("donor_group") == r.get("group_id")]
    tgif_ids = {s: {f"coco:{int(n)}" for n in ids} for s, ids in g(ext, "tgif_coco_ids", default={}).items()}
    wrong_split = [r["sample_id"] for r in tg if r["group_id"] not in tgif_ids.get(r["split"], set())]
    f_groups = {r["group_id"] for r in rows if r.get("dataset") == "opensdi_train_entire"}
    R.add("1.3", "TGIF", "No split leakage (photo-level) and no exact duplicates",
          ok(have_manifest and not multi and not dup_split and not dup_class and not donor_same and not wrong_split
             and not (f_groups & set(grp))),
          {"tgif_groups": len(grp), "groups_in_multiple_splits": len(multi), "examples": list(multi.items())[:5],
           "rows_not_in_official_tgif_split": len(wrong_split), "exact_duplicate_sets": len(dup),
           "cross_split": len(dup_split), "cross_class": len(dup_class), "splice_donor_same_photo": len(donor_same),
           "fclass_groups_that_are_tgif_photos": len(f_groups & set(grp)),
           "groups_per_split": [pilot.get("groups_per_split"), r1.get("groups_per_split")]},
          "recomputed from the manifest: 0 for every count (official TGIF COCO-id splits)")
    test_rows = [dict(r) for r in rows if r.get("split") == "testing"]
    guard = policy.frozen_test_guard(test_rows, frozen) if frozen else {}
    fz_sha = sha256_file(RES / "frozen_test_split.json")
    pk_sha = None
    pz = ROOT / "dist" / "aawf_colab_package.zip"
    if pz.exists():
        with zipfile.ZipFile(pz) as z:
            pk_sha = g(json.loads(z.read("ai_detection_module/PACKAGE_INFO.json")), "files",
                       "ai_detection_module/data/resources/frozen_test_split.json")
    R.add("1.4", "TGIF", "Frozen test split intact (905 rows / 83 photos) and guard clean",
          ok(guard.get("ok") and len(frozen.get("sample_ids", [])) == 905 and fz_sha == pk_sha),
          {"guard_recomputed": {k: guard.get(k) for k in ("frozen_rows", "present", "missing", "extra_d2_fallback_rows",
                                                           "extra_other", "ok")},
           "guard_in_run": {k: g(pilot, "frozen_test_guard", k) for k in ("present", "missing", "extra_other", "ok")},
           "frozen_file_sha256_matches_uploaded_package": fz_sha == pk_sha, "frozen_groups": len(frozen.get("group_ids", []))},
          "all 905 frozen rows present, no unapproved extra test rows, frozen file unchanged")
    wc2, wc1 = g(t, "wrong_category_control"), g(r1, "tgif", "wrong_category_control")
    m2, m1 = g(wc2, "median_auc", default=t.get("wrong_category_control_median_auc")), g(wc1, "median_auc")
    num = lambda x: isinstance(x, (int, float)) and not math.isnan(x)
    R.add("1.5", "TGIF", "Wrong-category mask negative control reproduces run 1",
          "BLOCKED" if not (num(m2) and num(m1)) else ok(abs(m2 - m1) < 1e-3),
          {"median_auc": [m2, m1], "n": [g(wc2, "n"), g(wc1, "n")]},
          "same median as run 1 (deterministic sample); BLOCKED if not reported")

    # ---------------- 2. non-AI ----------------
    nai = pilot.get("nonai", {})
    ref_f = {f["pair"]: f for f in ref.get("nonai_failures", [])}
    now_f = {f["pair"]: f for f in nfail}
    changed_rec = [p for p in set(ref_f) & set(now_f)
                   if (ref_f[p].get("method"), ref_f[p].get("reason")) != (now_f[p].get("method"), now_f[p].get("reason"))]
    R.add("2.1", "non-AI", "Non-AI generation counts and the 29 failure records reproduce run 1 (D2: preserved)",
          ok(nai.get("made") == g(r1, "nonai", "made") and set(ref_f) == set(now_f) and not changed_rec),
          {"made": [nai.get("made"), g(r1, "nonai", "made")], "failed": [nai.get("failed"), g(r1, "nonai", "failed")],
           "failure_methods": dict(collections.Counter(f.get("method") for f in nfail)),
           "failures_only_now": sorted(set(now_f) - set(ref_f))[:5], "failures_only_run1": sorted(set(ref_f) - set(now_f))[:5],
           "failure_records_changed": changed_rec[:5],
           "N_pixel_md5_differs_vs_run1": g(cmp, "pixel_md5_differs_by_class", "N", default=0)},
          "exact: same made count, same failure pairs/method/reason ([run 2, run 1]); N MD5 changes are reported, not graded")
    fb_rows = [r for r in rows if r.get("fallback_set")] or fallback
    fpair = lambda r: (r.get("fallback_for_failure") or {}).get("pair") if isinstance(r.get("fallback_for_failure"), dict) \
        else r.get("fallback_for_failure")
    fb_bad = [r["sample_id"] for r in fb_rows if not (fpair(r) in now_f and r.get("method_fallback_from")
                                                       and r["sample_id"].endswith("__fallback")
                                                       and "fallback/" in r.get("image_path", ""))]
    fb_test_eval = [r["sample_id"] for r in fb_rows if r.get("split") == "testing" and r.get("image_eval", True)
                    and not r.get("not_in_frozen_test")]
    fb_eval_in_manifest = [r["sample_id"] for r in rows if r.get("fallback_set") and r.get("split") == "testing"
                           and (r.get("image_eval") or r.get("pixel_eval"))]
    R.add("2.2", "non-AI", "D2 fallback set is separate, traceable and kept out of test evaluation",
          ok(fb_rows and not fb_bad and not fb_eval_in_manifest and nai.get("fallback_set_made", len(fb_rows))
             + nai.get("fallback_failed", 0) == len(now_f)),
          {"fallback_made": nai.get("fallback_set_made"), "fallback_failed": nai.get("fallback_failed"),
           "rows": len(fb_rows), "by_method": dict(collections.Counter(r.get("method") for r in fb_rows)),
           "by_split": dict(collections.Counter(r.get("split") for r in fb_rows)), "untraceable": fb_bad[:10],
           "testing_rows_enabled_for_eval": fb_eval_in_manifest[:10]},
          "every fallback row links to a preserved failure, is marked __fallback, lives under fallback/; testing rows not evaluated")
    N = [r for r in rows if r.get("image_class") == "N"]
    r1N = [r for r in (jsonl(r1dir / "manifests" / "phase2_colab_pilot_manifest.jsonl") or []) if r.get("image_class") == "N"]
    mask_mismatch, unmatched = [], []
    for r in N:
        ms = [acc.get(s) for s in r.get("matched_to", [])]
        if not ms or any(m is None for m in ms):
            unmatched.append(r["sample_id"]); continue
        if any(m.get("mask_path") != r.get("mask_path") or m.get("orig_path") != r.get("orig_path") for m in ms):
            mask_mismatch.append(r["sample_id"])

    def dist(rs, k):
        v = sorted(x[k] for x in rs if num(x.get(k)))
        return {"n": len(v), "min": round(v[0], 4), "p5": round(v[int(0.05 * (len(v) - 1))], 4),
                "median": round(v[len(v) // 2], 4)} if v else None
    N0 = [r for r in N if not r.get("fallback_set")]            # original N set: compared with run 1
    NF = [r for r in N if r.get("fallback_set")]                # D2 fallback set: new in run 2, reported separately
    qi, qc = dist(N0, "identical_out_mask"), dist(N0, "changed_in_mask")
    r1i, r1c = dist(r1N, "identical_out_mask"), dist(r1N, "changed_in_mask")
    m1i = min((x["identical_out_mask"] for x in r1N), default=None)
    m1c = min((x["changed_in_mask"] for x in r1N), default=None)
    below = [r["sample_id"] for r in N0 if m1i is not None and (r.get("identical_out_mask", 1) < m1i - 1e-12
                                                               or r.get("changed_in_mask", 1) < m1c - 1e-12)]
    R.add("2.3", "non-AI", "Non-AI edits use the same original + mask as their matched AI edits; quality within run-1 range",
          ok(N and not unmatched and not mask_mismatch and not below),
          {"N_rows": len(N), "by_method": dict(collections.Counter(r.get("method") for r in N)),
           "matched_P_missing": unmatched[:10], "orig_or_mask_differs_from_matched_P": mask_mismatch[:10],
           "identical_out_mask": [qi, r1i], "changed_in_mask": [qc, r1c], "below_run1_minimum": below[:10],
           "fallback_set_quality": {"identical_out_mask": dist(NF, "identical_out_mask"),
                                    "changed_in_mask": dist(NF, "changed_in_mask"), "by_method": dict(collections.Counter(r.get("method") for r in NF))}},
          "invariant: identical original and mask as matched P (all N incl. fallback); original N set not below run 1's minimum ([run 2, run 1]); fallback quality shown")
    md = g(rep["shortcuts"], "metadata", "tgif_only", default={})
    flags = {k: v.get("flags") for k, v in md.items() if isinstance(v, dict) and v.get("flags")}
    np_probe = g(rep["shortcuts"], "pixel_probe", "N_vs_P (tgif)", "loader", "probe_auc")
    R.add("2.4", "non-AI", "No metadata shortcut between TGIF A / N / P",
          "BLOCKED" if not md else ok(not flags),
          {"flags": flags, "max_single_feature_auc": {k: max((x for kk, x in v.items() if kk not in ("n", "n_pos") and num(x)),
                                                              default=None) for k, v in md.items() if isinstance(v, dict) and "n_pos" in v},
           "N_vs_P_pixel_probe_loader_auc": [np_probe, 0.518]},
          "shortcuts-module flags (TGIF rows only) must be empty; run 1 recomputed max 0.58; N vs P probe shown [run 2, run 1]")

    # ---------------- 3. OpenSDI / F candidates ----------------
    os_rep, fc = rep["opensdi_report"] or {}, rep["fclass_report"] or {}
    pet = rep["opensdi_partial_edit_type"] or {}
    partial_pixel = [r["sample_id"] for r in rows if "partial" in str(r.get("dataset")) and r.get("pixel_eval")]
    R.add("3.1", "OpenSDI", "OpenSDI scan complete and consistent with the packaged index; partial edits stay unverified",
          ok(os_rep.get("rows_scanned") == 300824 and g(os_rep, "identity_and_overlap", "packaged_index_matches_scan")
             and "mixed" in str(pet.get("conclusion")) and not partial_pixel),
          {"rows_scanned": os_rep.get("rows_scanned"), "expected": 300824,
           "packaged_index_matches_scan": g(os_rep, "identity_and_overlap", "packaged_index_matches_scan"),
           "duplicate_keys": g(os_rep, "identity_and_overlap", "duplicate_keys"),
           "partial_edit_type": pet.get("conclusion"), "pairs_measured": pet.get("pairs_measured"),
           "partial_rows_with_pixel_eval": len(partial_pixel)},
          "all 300,824 rows scanned (run 1 count); index identical; partial = mixed -> unverified_partial, no pixel labels")
    F = [r for r in rows if r.get("image_class") == "F"]
    FA = [r for r in rows if r.get("dataset") == "opensdi_train_entire" and r.get("image_class") == "A"]
    held = {"opensdi_test_entire": {f"coco:{n}" for n in idx.get("test_entire_ids", [])},
            "opensdi_test_unstructured": {f"coco:{n}" for n in idx.get("test_unstructured_nums", [])},
            "tgif_any_split": set().union(*tgif_ids.values()) if tgif_ids else set(),
            "cocoglide": {f"coco:{int(n)}" for n in ext.get("cocoglide_coco_ids", [])},
            "susy_sample": {f"coco:{int(n)}" for n in ext.get("susy_sample_coco_ids", [])}}
    fg = collections.defaultdict(set)
    for r in F + FA:
        fg[r["group_id"]].add(r["split"])
    overlap = {k: len(set(fg) & v) for k, v in held.items()}
    a_by = {(r["group_id"], r["split"]) for r in FA}
    unpaired = [r["sample_id"] for r in F if (r["group_id"], r["split"]) not in a_by]
    split_n = collections.Counter(r["split"] for r in F)
    frac = {k: round(v / max(1, len(F)), 3) for k, v in split_n.items()}
    R.add("3.2", "OpenSDI", "Class F photo-level isolation and pairing",
          ok(F and not unpaired and not any(overlap.values()) and all(len(v) == 1 for v in fg.values())),
          {"F_rows": len(F), "paired_A_rows": len(FA), "selected_pairs": fc.get("selected_pairs"),
           "candidates_after_holdout": fc.get("candidates_after_holdout"), "excluded": fc.get("excluded"),
           "split_counts": dict(split_n), "split_fractions": frac, "F_without_same_split_source_A": unpaired[:10],
           "groups_in_multiple_splits": sum(len(v) > 1 for v in fg.values()), "overlap_with_heldout_recomputed": overlap},
          "recomputed: every F has its source photo in the same split; 0 overlap with every held-out id set")
    ncc = [r.get("ncc_fake_vs_source") for r in F]
    ncc_v = [x for x in ncc if num(x)]
    coco = fc.get("coco_source_check", {})
    st = "BLOCKED" if coco.get("checked", 0) == 0 or coco.get("unreachable") else ok(
        len(ncc_v) == len(F) and F and max(ncc_v) < NCC_MAX and coco.get("verified"))
    R.add("3.3", "OpenSDI", "F source verification (fake unrelated to its source; source = COCO train2017)", st,
          {"ncc_fake_vs_source": {"n": len(ncc_v), "missing": len(ncc) - len(ncc_v),
                                  "max": max(ncc_v) if ncc_v else None, "median": sorted(ncc_v)[len(ncc_v) // 2] if ncc_v else None},
           "rejects": fc.get("rejects"), "reject_records": len(frej), "reject_examples": fc.get("reject_examples", [])[:5],
           "coco_source_check": {k: coco.get(k) for k in ("checked", "identical", "unreachable", "verified")},
           "coco_differences": coco.get("different", [])[:5]},
          f"every accepted F has NCC < {NCC_MAX}; COCO pixel check verified; BLOCKED if COCO unreachable")

    # ---------------- 4. F shortcuts ----------------
    pp = g(rep["shortcuts"], "pixel_probe", default={})
    gate = g(pp, "F_vs_same_source_A (GATE)", default={})
    auc_m = g(gate, "matched", "probe_auc")
    R.add("4.1", "F shortcuts", "F gate: pixel-statistics probe, F vs same-source A, matched preprocessing",
          "BLOCKED" if not num(auc_m) else ok(auc_m <= F_GATE),
          {"probe_auc": {p: g(gate, p, "probe_auc") for p in ("raw", "loader", "canonical", "matched")},
           "n": g(gate, "matched", "n"), "n_groups": g(gate, "matched", "n_groups"),
           "notebook_gate": pilot.get("f_shortcut_gate"),
           "top_single_features_matched": sorted((g(gate, "matched", "single_feature_auc", default={}) or {}).items(),
                                                 key=lambda kv: -abs(kv[1] - 0.5))[:4],
           "run1_canonical": "0.78-0.82 (FAIL)"},
          f"readiness report section 5: probe AUC <= {F_GATE} (the notebook's 0.65-0.75 'WARN' band counts as FAIL here)")
    cross = {k: g(pp, k, "matched", "probe_auc") for k in ("F_vs_tgif_A_N_P", "coco_train_A_vs_tgif_A (source)")}
    vals = [v for v in cross.values() if num(v)]
    R.add("4.2", "F shortcuts", "Dataset/source-domain cue: OpenSDI images vs TGIF images after matched preprocessing",
          "BLOCKED" if not vals or max(vals) > F_GATE else "PASS",
          {"matched_probe_auc": cross,
           "raw_probe_auc": {k: g(pp, k, "raw", "probe_auc") for k in cross},
           "interpretation": "F vs TGIF classes and OpenSDI-real vs TGIF-real both measure the source domain. If the "
                             "real-vs-real AUC is as high as F-vs-TGIF, the separation is the source, not AI."},
          f"no approved threshold: PASS only if <= {F_GATE} (the F gate value); otherwise BLOCKED for your decision on mitigation")
    fmd = g(rep["shortcuts"], "metadata", "tgif_plus_F", "F_vs_rest", default={})
    R.add("4.3", "F shortcuts", "F metadata (size, format, bytes/pixel) in the stored files",
          "BLOCKED" if not fmd else ok(not fmd.get("flags")),
          {"flags": fmd.get("flags"), "auc": {k: v for k, v in fmd.items() if k not in ("flags", "n", "n_pos")},
           "F_formats": dict(collections.Counter(r.get("format") for r in F)),
           "F_source_A_formats": dict(collections.Counter(r.get("format") for r in FA)),
           "note": "raw files differ by design (OpenSDI JPEG vs TGIF PNG); Phase 3 must apply the matched loader to every class"},
          "shortcuts-module flags must be empty on raw metadata; a FAIL makes the matched loader a hard Phase 3 requirement")

    # ---------------- 5. LaMa ----------------
    la, ld = rep["lama_audit"] or {}, rep["lama_reference_diagnosis"] or {}
    psnr = la.get("reference_psnr_db", g(ld, "reference_check", "psnr_vs_reference_db"))
    R.add("5.1", "LaMa", "LaMa reference check (Carve/LaMa-ONNX model card output)",
          "BLOCKED" if not num(psnr) else ok(psnr >= LAMA_DB),
          {"psnr_db": [psnr, 23.06], "diagnosis_best": ld.get("best"),
           "top_variants": (ld.get("variants") or [])[:5], "source_sizes": ld.get("source_sizes")},
          f">= {LAMA_DB} dB ([run 2, run 1])")
    lrows = [r for r in rows if r.get("edit_family") == "learned_inpainting"]
    passed = num(psnr) and psnr >= LAMA_DB
    R.add("5.2", "LaMa", "LaMa exclusion enforced while the reference check fails; diagnosis preserved",
          ok(rep["lama_reference_diagnosis"] is not None and (passed or (not lrows and not la.get("accepted_for_evaluation")))
             and not [r for r in lrows if r.get("split") == "training"]),
          {"diagnosis_file_present": rep["lama_reference_diagnosis"] is not None, "lama_rows": len(lrows),
           "accepted_for_evaluation": la.get("accepted_for_evaluation"), "run1_rows_despite_failed_gate": 40},
          "below 30 dB: 0 LaMa rows and not accepted for evaluation; never in training")

    # ---------------- 6. labels and balance ----------------
    bad_lab = []
    for r in rows:
        try:
            exp = LETTER[L.image_class(r["edit_kind"])]
        except (KeyError, ValueError):
            exp = None
        v = str(r.get("variant", ""))
        fam = r.get("edit_family")
        if exp != r.get("image_class"):
            bad_lab.append((r["sample_id"], "image_class vs edit_kind"))
        elif r.get("dataset") == "tgif" and r["image_class"] == "P" and fam != "learned_inpainting" and (
                (v.endswith("-sp") and r["edit_kind"] != "ai_spliced") or (v.endswith("-fr") and r["edit_kind"] != "ai_regenerated")):
            bad_lab.append((r["sample_id"], "TGIF variant vs edit_kind"))
        elif r["image_class"] == "F" and not (r.get("dataset") == "opensdi_train_entire" and "/fake" in v):
            bad_lab.append((r["sample_id"], "F not from OpenSDI entire/fake"))
        elif r["image_class"] == "A" and r.get("dataset") == "opensdi_train_entire" and "/real" not in v:
            bad_lab.append((r["sample_id"], "OpenSDI A not entire/real"))
    shift = [r for r in rows if r.get("validation_path") == "shift_corrected"]
    d1_bad = [r["sample_id"] for r in shift if r.get("pixel_eval") is not False]
    R.add("6.1", "labels", "Labels consistent with edit kind and source; unchanged from run 1; D1 applied",
          ok(have_manifest and not bad_lab and not cmp.get("image_class_differs") and len(shift) == 52 and not d1_bad),
          {"rows_checked": len(rows), "inconsistent": bad_lab[:10], "n_inconsistent": len(bad_lab),
           "class_changed_vs_run1": cmp.get("image_class_differs"), "shift_corrected_rows": len(shift),
           "shift_corrected_pixel_eval_not_false": d1_bad[:10], "decision_counts": pilot.get("decision_counts")},
          "image class derived from edit_kind (labels.EDIT_KINDS); TGIF -sp/-fr mapping; F only OpenSDI entire/fake; D1: 52 rows pixel_eval False")
    cnt = collections.Counter((r["split"], r["image_class"]) for r in rows if not r.get("fallback_set")
                              and r.get("edit_family") != "learned_inpainting")
    table = {s: {c: cnt.get((s, c), 0) for c in "ANPF"} for s in ("training", "validation", "testing", "testing_candidate")}
    need = [f"{s}:{c}" for s in ("training", "validation") for c in "ANPF" if not table[s][c]]
    R.add("6.2", "labels", "All four classes present in training and validation", ok(not need),
          {"counts": table, "missing": need, "run1_class_distribution": r1.get("class_distribution"),
           "ratios_training": {c: round(table["training"][c] / max(1, sum(table["training"].values())), 3) for c in "ANPF"}},
          "A, N, P, F each > 0 in training and validation (balance itself has no approved threshold: shown for decision)")
    R.add("6.3", "labels", "Class F in the frozen test split", "BLOCKED",
          {"testing_candidate": table["testing_candidate"], "frozen_test_F": table["testing"]["F"],
           "status": "the F testing_candidate part needs your approval before it joins the frozen test split"},
          "waits for your approval (frozen test split is not changed without it)")

    # ---------------- 7. backup ----------------
    arch = imp.get("archives", {})
    expected_arch = ["fclass", "reviews", "tgif_derived_change", "tgif_derived_fallback", "tgif_derived_nonai"]
    not_dl = [k for k in expected_arch if g(arch, k, "status") in (None, "tar_not_downloaded")]
    failed = {k: v for k, v in arch.items() if v.get("status") == "FAILED"}
    R.add("7.1", "backup", "Dataset archives: tar sha256 and every member's sha256 match their manifests",
          "BLOCKED" if not_dl and not failed else ok(not failed),
          {k: {kk: v.get(kk) for kk in ("status", "members", "manifest_files", "n_bad", "n_missing", "tar_sha256_ok")}
           for k, v in arch.items()} | {"not_downloaded": not_dl},
          "recomputed on the laptop by tools/import_phase2_run.py; BLOCKED for archives not downloaded")
    mans = {k: set(jload(store / "datasets" / f"{k}.manifest.json", {}).get("files", {})) if store else set()
            for k in expected_arch}
    prefix = {"tgif_derived/nonai/": ("tgif_derived_nonai", "nonai/"), "tgif_derived/fallback/": ("tgif_derived_fallback", ""),
              "tgif_derived/change/": ("tgif_derived_change", ""), "fclass/": ("fclass", "")}
    miss = collections.defaultdict(list)
    raw = jload(work / "reports" / "tgif_raw_pilot_sha256.json", {}) or {}
    raw_keys = set(raw.get("files", raw)) if isinstance(raw, dict) else set()

    def check_path(pth):
        if not pth:
            return
        for pre, (an, sub) in prefix.items():
            if pth.startswith(pre):
                rel = pth[len(pre):]
                cands = {rel, sub + rel, pth}
                if not (cands & mans[an]):
                    miss[an].append(pth)
                return
        if pth.startswith("tgif/") and raw_keys and pth not in raw_keys:
            miss["tgif_raw_sha256_list"].append(pth)
    for r in rows:
        for k in ("image_path", "change_path", "donor_mask_path"):
            check_path(r.get(k))
        if r.get("dataset") == "tgif":
            check_path(r.get("orig_path")); check_path(r.get("mask_path"))
    for r in rejects:
        check_path(r.get("change_path"))
        if r.get("review_sheet") and rv_names and r["review_sheet"] not in rv_names:
            miss["reviews"].append(r["review_sheet"])
    R.add("7.2", "backup", "No missing files: every manifest path is in an archive (derived) or in the raw sha256 list (TGIF)",
          "BLOCKED" if not store or not any(mans.values()) else ok(not miss),
          {"missing_by_archive": {k: {"n": len(v), "examples": v[:5]} for k, v in miss.items()},
           "archive_manifest_files": {k: len(v) for k, v in mans.items()}, "raw_tgif_sha256_entries": len(raw_keys)},
          "every derived image / change map / review sheet referenced by a row is inside its archive manifest")
    bi = rep["backup_index"] or {}
    st_files = imp.get("files", {})
    bad_bi = {k: v for k, v in (bi.get("archives") or {}).items()
              if not (v.get("verified") or v.get("remote") in ("already up to date", "uploaded") or "verified" in json.dumps(v)
                      or v.get("skipped") == "empty")}
    R.add("7.3", "backup", "Run state saved: work_state.tar complete, previous state kept, backup index clean",
          ok(not missing_reports and not used_rebuilt and "work_state.tar" in st_files and not bad_bi),
          {"work_state_tar_bytes": g(st_files, "work_state.tar", "bytes"), "prev_tar": "work_state.prev.tar" in st_files,
           "backup_index": {k: {kk: v.get(kk) for kk in ("remote", "n_files", "skipped", "verified")}
                            for k, v in (bi.get("archives") or {}).items()},
           "entries_not_verified": list(bad_bi), "store": bi.get("store"),
           "missing_from_work_state_tar": used_rebuilt},
          "work_state.tar has all key reports; every archive in backup_index uploaded/verified (empty LaMa archive allowed)")

    # ---------------- 8. readiness ----------------
    s = R.status
    r1_ok = all(s(c) == "PASS" for c in ("0.1", "1.1", "1.2", "1.3", "1.4", "2.1", "2.2", "2.3", "7.1", "7.2", "7.3"))
    r2 = "PASS" if s("5.1") == "PASS" else ("BLOCKED" if s("5.2") == "PASS" else "FAIL")
    r3_parts = [s(c) for c in ("3.2", "3.3", "4.1")]
    r3 = "PASS" if all(x == "PASS" for x in r3_parts) else ("FAIL" if "FAIL" in r3_parts else "BLOCKED")
    R.add("8.1", "readiness", "R1: persistent, reproducible rerun with corrected reports", "PASS" if r1_ok else
          ("FAIL" if any(s(c) == "FAIL" for c in ("1.1", "1.3", "1.4", "2.1", "7.1", "7.2", "7.3")) else "BLOCKED"),
          {"depends_on": "0.1 1.1 1.2 1.3 1.4 2.1 2.2 2.3 7.1 7.2 7.3"}, "readiness report section 8, R1")
    R.add("8.2", "readiness", "R2: LaMa >= 30 dB, or LaMa dropped from the external tests", r2,
          {"reference": s("5.1"), "exclusion_enforced": s("5.2"),
           "decision_needed": "fix the I/O convention (see diagnosis) or drop LaMa" if r2 == "BLOCKED" else None},
          "readiness report section 8, R2: BLOCKED = check failed, exclusion holds, your decision needed")
    R.add("8.3", "readiness", "R3: class F built, verified and through the shortcut gate", r3,
          {"parts": dict(zip(("3.2", "3.3", "4.1"), r3_parts))}, "readiness report section 8, R3")
    overall = "PASS" if all(s(c) == "PASS" for c in ("8.1", "8.2", "8.3")) else (
        "FAIL" if any(s(c) == "FAIL" for c in ("8.1", "8.2", "8.3")) else "BLOCKED")
    R.add("8.4", "readiness", "Phase 2 ready for Phase 3 (R1-R3); R4 (scale) and R5 (evaluation protocol) still needed before training",
          overall, {"R4": "your choice of tier T1/T2/T3 and D5", "R5": "evaluation protocol in writing"},
          "Phase 3 can start when R1-R3 pass (readiness report section 8)")

    # ---------------- comparison table + write ----------------
    sc1 = g(r1sc, "pixel_probe", default={})
    comp = [("TGIF edited images seen", t.get("edited_seen"), g(r1, "tgif", "edited_seen")),
            ("TGIF valid pairs", t.get("valid_pairs"), g(r1, "tgif", "valid_pairs")),
            ("  primary / shift-corrected", t.get("valid_by_path"), g(r1, "tgif", "valid_by_path")),
            ("TGIF rejects", t.get("rejects"), g(r1, "tgif", "rejects")),
            ("Wrong-category control median AUC", m2, m1),
            ("Non-AI made / failed", [nai.get("made"), nai.get("failed")], [g(r1, "nonai", "made"), g(r1, "nonai", "failed")]),
            ("D2 fallback rows", nai.get("fallback_set_made"), "n/a"),
            ("Groups per split", pilot.get("groups_per_split"), r1.get("groups_per_split")),
            ("Class F rows (train/val/test-candidate)", dict(split_n), "100 candidate sample only"),
            ("F gate probe AUC (matched)", auc_m, "canonical 0.78-0.82"),
            ("N vs P probe AUC (loader)", np_probe, 0.518),
            ("LaMa reference PSNR (dB)", psnr, 23.06),
            ("LaMa rows produced", len(lrows), 40),
            ("Storage", pilot.get("store"), "VM disk only (lost)"),
            ("Stage seconds", pilot.get("stage_seconds"), r1.get("stage_seconds"))]
    out = {"generated_from": str(run), "criteria": R.items, "overall": overall,
           "run1_comparison": [{"metric": m, "run2": x, "run1": y} for m, x, y in comp]}
    os.makedirs(a.out, exist_ok=True)
    jp, mp = pathlib.Path(a.out) / "phase2_run2_validation.json", pathlib.Path(a.out) / "PHASE2_RUN2_VALIDATION.md"
    jp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    c = collections.Counter(i["status"] for i in R.items)
    md = [f"# Phase 2 run 2 validation ({pilot.get('run_id')}, generated {pilot.get('generated')})", "",
          f"**Overall: {overall}**  ({c['PASS']} PASS, {c['FAIL']} FAIL, {c['BLOCKED']} BLOCKED)", "",
          ("**Stage K outputs were missing from the run and were rebuilt on the laptop from the saved parts:** "
           + ", ".join(used_rebuilt) + ". ") * bool(used_rebuilt) + "Computed by `tools/validate_phase2_run2.py` from the imported run (manifests re-checked, not only the notebook's summaries). "
          "A successful backup is graded separately (area 7) and does not imply the data passed.",
          "PASS = documented threshold holds; FAIL = it does not; BLOCKED = missing input, no approved threshold, or waiting for your decision.",
          ""]
    if a.notes and os.path.exists(a.notes):
        md += [open(a.notes, encoding="utf-8").read().strip(), "", "## Criteria"]
    md += ["| # | Area | Criterion | Status | Rule |", "|---|---|---|---|---|"]
    md += [f"| {i['id']} | {i['area']} | {i['title']} | **{i['status']}** | {i['rule']} |" for i in R.items]
    md += ["", "## Run 2 vs run 1", "| Metric | Run 2 | Run 1 |", "|---|---|---|"]
    md += [f"| {m} | `{json.dumps(x, default=str)}` | `{json.dumps(y, default=str)}` |" for m, x, y in comp]
    md += ["", "## Evidence per criterion"]
    for i in R.items:
        md += ["", f"### {i['id']} {i['title']}: {i['status']}", "```json", json.dumps(i["evidence"], indent=1, default=str)[:3000], "```"]
    mp.write_text("\n".join(md) + "\n", encoding="utf-8")
    for i in R.items:
        print(f"{i['id']:4s} {i['status']:8s} {i['title']}")
    print(f"\nOVERALL: {overall}\nwrote {mp}\nwrote {jp}")


if __name__ == "__main__":
    main()
