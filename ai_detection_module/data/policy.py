"""Recorded user decisions (resources/decisions.json) applied as row annotations, never as label changes,
plus the frozen-test guard, the run-1 reproducibility comparison and the D2 fallback set.
"""
from __future__ import annotations
import collections
import hashlib
import json
import os

from . import nonai_build

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
FALLBACK_METHODS = ("telea", "ns", "splice")      # copy-move is the method that failed


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def apply_decisions(rows):
    """D1: shift-corrected P rows keep their image-level label but are excluded from pixel-level evaluation.
    LaMa rows: excluded from accepted evaluation unless `lama_ok` was set on them by a passed reference check.
    Adds fields only; image_class / edit_kind / split are never changed. Returns counts."""
    c = collections.Counter()
    for r in rows:
        r.setdefault("pixel_eval", r.get("image_class") in ("P", "N", "A") and r.get("dataset") == "tgif")
        r.setdefault("image_eval", True)
        if r.get("validation_path") == "shift_corrected":
            r["pixel_eval"] = False
            r["pixel_eval_excluded_reason"] = "D1 (2026-11-20): shift-corrected pair; image-level label only"
            c["D1_shift_corrected_pixel_excluded"] += 1
        if r.get("edit_family") == "learned_inpainting" and not r.get("lama_reference_ok"):
            r["image_eval"] = r["pixel_eval"] = False
            r["eval_excluded_reason"] = "LaMa reference check not passed"
            c["lama_excluded"] += 1
    return dict(c)


def frozen_test_guard(rows, frozen=None):
    """Rows in split 'testing' that are not in the frozen list are flagged and excluded from evaluation;
    frozen rows that are missing are listed. The frozen list itself is never edited here."""
    frozen = frozen or load("frozen_test_split.json")
    fz = set(frozen["sample_ids"])
    test = [r for r in rows if r.get("split") == "testing" and r.get("edit_family") != "learned_inpainting"]
    present = {r["sample_id"] for r in test}
    extra = []
    for r in test:
        if r["sample_id"] not in fz:
            r["not_in_frozen_test"] = True
            r["image_eval"] = r["pixel_eval"] = False
            extra.append(r["sample_id"])
    missing = sorted(fz - present)
    fallback = [s for s in extra if s.endswith("__fallback")]
    other = [s for s in extra if not s.endswith("__fallback")]
    return {"frozen_rows": len(fz), "present": len(fz & present), "missing": len(missing), "missing_examples": missing[:20],
            "extra_flagged": len(extra), "extra_d2_fallback_rows": len(fallback), "extra_other": len(other),
            "extra_examples": other[:20], "ok": not missing and not other}


def compare_to_run1(rows, rejects, nonai_fail, ref=None):
    """Reproducibility: same accepted/rejected sample ids, same pixel MD5s, same non-AI failures as run 1."""
    ref = ref or load("run1_reference.json")
    a = {r["sample_id"]: r for r in rows if r.get("dataset") == "tgif" and r.get("edit_family") != "learned_inpainting"}
    b = {r["sample_id"]: r for r in ref["rows"] if r.get("edit_family") != "learned_inpainting"}
    common = set(a) & set(b)
    md5_diff = [s for s in common if a[s].get("pixel_md5") != b[s].get("pixel_md5")]
    path_diff = [s for s in common if a[s].get("validation_path") != b[s].get("validation_path")]
    class_diff = [s for s in common if a[s].get("image_class") != b[s].get("image_class")]
    rj_a, rj_b = {r["sample_id"] for r in rejects}, {r["sample_id"] for r in ref["rejects"]}
    nf_a, nf_b = {f["pair"] for f in nonai_fail}, {f["pair"] for f in ref["nonai_failures"]}
    md5_by_class = collections.Counter(a[s]["image_class"] for s in md5_diff)
    out = {"accepted_only_now": len(set(a) - set(b)), "accepted_only_run1": len(set(b) - set(a)), "common": len(common),
           "pixel_md5_differs": len(md5_diff), "pixel_md5_differs_by_class": dict(md5_by_class),
           "validation_path_differs": len(path_diff), "image_class_differs": len(class_diff),
           "rejects_only_now": sorted(rj_a - rj_b)[:20], "rejects_only_run1": sorted(rj_b - rj_a)[:20],
           "nonai_failures_same": nf_a == nf_b,
           "examples": {"only_now": sorted(set(a) - set(b))[:10], "only_run1": sorted(set(b) - set(a))[:10], "md5": md5_diff[:10]}}
    out["identical"] = (not out["accepted_only_now"] and not out["accepted_only_run1"] and not md5_diff and not path_diff
                        and not class_diff and rj_a == rj_b and out["nonai_failures_same"])
    out["note"] = ("P/A pixel MD5s come from TGIF files and must match exactly. N MD5s can differ if OpenCV's inpainting "
                   "implementation changed between Colab images; that is reported, not hidden.")
    return out


def build_nonai_fallback(failures, p_rows, base, out_root):
    """D2: one explicitly recorded fallback N edit per failed (original, mask) pair. The method is a deterministic
    hash choice among FALLBACK_METHODS. Writes under <out_root>/fallback/, never over the original N set, and
    never alters the failure records (a copy of each is attached as `fallback_for_failure`)."""
    rows, fails = [], []
    for f in failures:
        split = f["split"]
        opath, mpath = f["pair"].split("|")
        matched = [r for r in p_rows if r.get("split") == split and r.get("orig_path") == opath and r.get("mask_path") == mpath]
        if not matched:
            fails.append({**f, "fallback_reason": "matched P rows not found in this run"}); continue
        meth = FALLBACK_METHODS[int(hashlib.md5(("fallback|" + f["pair"]).encode()).hexdigest(), 16) % len(FALLBACK_METHODS)]
        donors = sorted({(r["orig_path"], r["group_id"]) for r in p_rows if r.get("split") == split and r.get("orig_path")})
        n, fl, _ = nonai_build.build_nonai(matched, base, os.path.join(out_root, "fallback"), donor_pool=donors, methods=(meth,))
        for r in n:
            r.update({"fallback_set": "nonai_fallback_v1", "method_fallback_from": f["method"],
                      "fallback_method_rule": "md5('fallback|'+pair) % [telea, ns, splice]",
                      "fallback_for_failure": dict(f), "derived_by": "aawf_nonai_v2_fallback",
                      "sample_id": r["sample_id"] + "__fallback"})
        rows += n
        fails += [{**x, "fallback_for_failure": dict(f)} for x in fl]
    return rows, fails


# ------------------------------------------------------------------------------------------------ run 3
D5_RULE = ("TGIF-D5 (TGIF variation selection; not the F2 generator assignment F2-D5): per (orig_path, mask_path, variant) the stored training variation is k = sha256('aawf_d5|orig|mask|variant') mod 3; "
           "if variation k was rejected, the next accepted one in order k+1, k+2 (mod 3) is stored. All variations are still "
           "validated and their rows/rejects kept; unstored rows get stored=False with their TGIF file name and sha256.")


def d5_pick(orig_path, mask_path, variant):
    import hashlib
    return int(hashlib.sha256(f"aawf_d5|{orig_path}|{mask_path}|{variant}".encode()).hexdigest()[:16], 16) % 3


def d5_select(rows, splits=("training",)):
    """Annotate TGIF P rows of the given splits with d5_stored True/False (labels unchanged). Rows of other
    splits are untouched (validation and the frozen test keep all variations). Returns counts."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r.get("dataset") == "tgif" and r.get("image_class") == "P" and r.get("split") in splits:
            groups[(r["orig_path"], r["mask_path"], r["variant"])].append(r)
    c = collections.Counter()
    for (o, m, v), rs in groups.items():
        k = d5_pick(o, m, v)
        by_var = {int(r.get("var_id", 0)): r for r in rs}
        choice = next((by_var[(k + j) % 3] for j in range(3) if (k + j) % 3 in by_var), None)
        for r in rs:
            r["d5_stored"] = r is choice
            r["d5_rule"] = "aawf_d5_v1"
            r["d5_first_choice"] = k
            c["stored" if r is choice else "validated_not_stored"] += 1
        if choice is not None and int(choice.get("var_id", 0)) != k:
            c["first_choice_rejected_used_next"] += 1
    return dict(c)


def t1_sample(photo_categories, n=400, must_include=(), salt="aawf_t1_v1"):
    """photo_categories: {coco_id: category}. Stratified by category, ordered by sha256(salt|id); the pilot's
    photos (must_include) are always kept. Returns sorted list of ids."""
    import hashlib
    hv = lambda i: int(hashlib.sha256(f"{salt}|{i}".encode()).hexdigest()[:16], 16)
    chosen = {int(i) for i in must_include if int(i) in photo_categories}
    by_cat = collections.defaultdict(list)
    for i, c in photo_categories.items():
        if int(i) not in chosen:
            by_cat[c].append(int(i))
    for c in by_cat:
        by_cat[c].sort(key=hv)
    cats = sorted(by_cat)
    k = 0
    while len(chosen) < n and any(by_cat.values()):
        c = cats[k % len(cats)]
        if by_cat[c]:
            chosen.add(by_cat[c].pop(0))
        k += 1
    return sorted(chosen)


def fallback_training_candidates(fb_rows, all_rows, run1_n_rows, archive_files=None):
    """D2 fallback edits as TRAINING CANDIDATES only (approved 2026-11-21), after quality and leakage checks.
    Rows stay distinguishable (fallback_set kept); this adds `training_candidate` and `candidate_checks`.
    Checks: training split; source photo not in validation/testing; original + mask identical to the matched
    accepted P rows; quality not below run 1's accepted N minimum (identical_out_mask, changed_in_mask);
    no exact pixel duplicate of any other row; image present in the fallback archive (if a list is given)."""
    by_id = {r["sample_id"]: r for r in all_rows}
    groups_other = {r["group_id"] for r in all_rows if r.get("split") in ("validation", "testing")}
    min_iom = min(r["identical_out_mask"] for r in run1_n_rows)
    min_cim = min(r["changed_in_mask"] for r in run1_n_rows)
    md5 = collections.Counter(r.get("pixel_md5") for r in all_rows if r.get("pixel_md5"))
    out, c = [], collections.Counter()
    for r in fb_rows:
        ms = [by_id.get(s) for s in r.get("matched_to", [])]
        checks = {"training_split": r.get("split") == "training",
                  "photo_not_in_val_or_test": r["group_id"] not in groups_other,
                  "same_orig_and_mask_as_matched_P": bool(ms) and all(m is not None and m.get("orig_path") == r.get("orig_path")
                                                                     and m.get("mask_path") == r.get("mask_path") for m in ms),
                  "identical_out_mask_ge_run1_min": r.get("identical_out_mask", 0) >= min_iom,
                  "changed_in_mask_ge_run1_min": r.get("changed_in_mask", 0) >= min_cim,
                  "no_pixel_duplicate": md5.get(r.get("pixel_md5"), 0) <= 1}
        if archive_files is not None:
            checks["in_fallback_archive"] = any(r["image_path"].endswith(f) for f in archive_files)
        rr = dict(r)
        rr["candidate_checks"] = checks
        rr["training_candidate"] = all(checks.values())
        rr["training_candidate_rule"] = "aawf_fallback_candidate_v1 (approved 2026-11-21: training candidates only)"
        out.append(rr)
        c["candidate" if rr["training_candidate"] else "not_candidate"] += 1
        for k, v in checks.items():
            if not v:
                c[f"failed:{k}"] += 1
    return out, dict(c), {"run1_N_min_identical_out_mask": min_iom, "run1_N_min_changed_in_mask": min_cim}
