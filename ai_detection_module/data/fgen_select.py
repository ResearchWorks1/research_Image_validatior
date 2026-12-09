"""F2 source selection: which COCO train2017 photos are turned into fully AI-generated images, by which
generator, with which caption, seed and split. Deterministic (hash-based), built once on the laptop and
packaged, so the GPU notebook only executes a fixed, reviewable list.

Methodology
  * Pool: COCO train2017 images that have captions, minus every held-out id set:
      TGIF (all splits), CocoGlide, SuSy sample, OpenSDI test entire + unstructured, OpenSDI train entire,
      and every number seen anywhere in the OpenSDI scan (all types). OpenSDI therefore stays usable as an
      external evaluation set, and no F2 photo can share a source with TGIF.
    Shape filter: short side >= 256 px and aspect <= 2.0 (recorded counts).
  * Order: sha256("aawf_f2_v1|order|<id>"). The first N_TRAIN_GEN photos are assigned to one training
    generator by sha256(...|gen|id) mod 3; the next N_HELDOUT photos to the held-out generator (FLUX).
  * Split (training generators): sha256(...|split|coco:<id>) mod 100: <70 training, <85 validation, else
    testing_candidate (pending approval; never part of the frozen test split). Held-out generator photos:
    split 'testing_candidate_unseen_generator'.
  * Prompt: one of the photo's COCO captions, index sha256(...|caption|id) mod n_captions, text unmodified
    except strip(). Seed: sha256(...|seed|id|generator) mod 2**31. Pilot: the first PILOT_PER_GEN of each
    generator in order.
Outputs: list of selection rows (see `select`). Nothing here reads images.
"""
from __future__ import annotations
import collections
import hashlib

SALT = "aawf_f2_v1"
TRAIN_GENERATORS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"]
HELDOUT_GENERATOR = "flux1_schnell"
N_TRAIN_GEN, N_HELDOUT, PILOT_PER_GEN = 4200, 600, 60
SPLIT_RULE = f"sha256({SALT}|split|group) mod 100: <70 training, <85 validation, else testing_candidate"


def h(*parts) -> int:
    return int(hashlib.sha256("|".join([SALT, *map(str, parts)]).encode()).hexdigest()[:16], 16)


def split_of(group_id: str) -> str:
    v = h("split", group_id) % 100
    return "training" if v < 70 else "validation" if v < 85 else "testing_candidate"


def exclusion_sets(index: dict, external_ids: dict, opensdi_scan_nums=None) -> dict:
    """{reason: set(int coco id)}; every id here is barred from F2."""
    ex = {"tgif_any_split": {int(n) for s in external_ids.get("tgif_coco_ids", {}).values() for n in s},
          "cocoglide": {int(n) for n in external_ids.get("cocoglide_coco_ids", [])},
          "susy_sample": {int(n) for n in external_ids.get("susy_sample_coco_ids", [])},
          "opensdi_test_entire": {int(n) for n in index.get("test_entire_ids", [])},
          "opensdi_test_unstructured": {int(n) for n in index.get("test_unstructured_nums", [])},
          "opensdi_train_entire": {int(n) for k in ("fake", "real")
                                   for ns in index.get("train_entire", {}).get(k, {}).values() for n in ns}}
    if opensdi_scan_nums is not None:
        ex["opensdi_any_scanned_number"] = {int(n) for n in opensdi_scan_nums}
    return ex


def eligible(captions_json: dict, excl: dict, min_side=256, max_aspect=2.0):
    """captions_json: COCO captions_train2017.json (dict with 'images', 'annotations', 'licenses')."""
    caps = collections.defaultdict(list)
    for a in captions_json["annotations"]:
        caps[a["image_id"]].append((a["id"], a["caption"]))
    lic = {l["id"]: l for l in captions_json.get("licenses", [])}
    barred = set().union(*excl.values()) if excl else set()
    out, why = [], collections.Counter()
    for im in captions_json["images"]:
        i = im["id"]
        hit = [k for k, v in excl.items() if i in v]
        for k in hit:
            why[f"excluded:{k}"] += 1
        if i in barred:
            continue
        w, hh = im["width"], im["height"]
        if i not in caps:
            why["no_caption"] += 1; continue
        if min(w, hh) < min_side or max(w, hh) / min(w, hh) > max_aspect:
            why["shape_filter"] += 1; continue
        c = [t for _, t in sorted(caps[i])]                     # ordered by annotation id: stable
        out.append({"coco_id": i, "file_name": im["file_name"], "width": w, "height": hh,
                    "coco_url": im.get("coco_url"), "flickr_url": im.get("flickr_url"),
                    "license_id": im.get("license"), "license_name": (lic.get(im.get("license")) or {}).get("name"),
                    "captions": c})
    return out, dict(why)


def select(pool, n_train_gen=N_TRAIN_GEN, n_heldout=N_HELDOUT, pilot_per_gen=PILOT_PER_GEN):
    ranked = sorted(pool, key=lambda r: h("order", r["coco_id"]))
    if len(ranked) < n_train_gen + n_heldout:
        raise ValueError(f"pool too small: {len(ranked)}")
    rows, rank_in_gen = [], collections.Counter()
    for k, r in enumerate(ranked[:n_train_gen + n_heldout]):
        i = r["coco_id"]
        gen = TRAIN_GENERATORS[h("gen", i) % len(TRAIN_GENERATORS)] if k < n_train_gen else HELDOUT_GENERATOR
        group = f"coco:{i}"
        split = split_of(group) if gen != HELDOUT_GENERATOR else "testing_candidate_unseen_generator"
        ci = h("caption", i) % len(r["captions"])
        rows.append({"coco_id": i, "group_id": group, "generator": gen, "split": split,
                     "split_rule": SPLIT_RULE if gen != HELDOUT_GENERATOR else "held-out generator photos (order rank >= N_TRAIN_GEN)",
                     "order_rank": k, "rank_in_generator": rank_in_gen[gen], "pilot": rank_in_gen[gen] < pilot_per_gen,
                     "prompt": r["captions"][ci].strip(), "caption_index": ci, "n_captions": len(r["captions"]),
                     "seed": h("seed", i, gen) % (2 ** 31), "source_width": r["width"], "source_height": r["height"],
                     "source_file": r["file_name"], "source_url": r["coco_url"], "flickr_url": r["flickr_url"],
                     "license_id": r["license_id"], "license_name": r["license_name"], "selection_salt": SALT})
        rank_in_gen[gen] += 1
    return rows


def summary(rows):
    c = collections.Counter((r["generator"], r["split"]) for r in rows)
    p = collections.Counter((r["generator"], r["split"]) for r in rows if r["pilot"])
    return {"total": len(rows), "by_generator_split": {f"{g}|{s}": n for (g, s), n in sorted(c.items())},
            "pilot_by_generator_split": {f"{g}|{s}": n for (g, s), n in sorted(p.items())},
            "pilot_total": sum(p.values())}
