"""Rebuild notebook stage K (decisions, frozen-test guard, run-1 comparison, report, manifests) on the laptop
from an imported run's saved per-unit parts, when stage K did not complete on Colab.

    .venv\Scripts\python.exe tools\rebuild_stage_k.py [--run-dir data/colab_runs/phase2_run2_clean]

Reads <run>/work/ (never modified) and writes <run>/reconstructed/{reports,manifests}/ plus rebuild_log.json.
The code mirrors stage K in tools/build_phase2_notebook.py line for line; no images are read, so nothing is
recomputed except row assembly and bookkeeping. Values the notebook took from earlier stages (F gate, F report,
LaMa audit, partial edit type, leakage, stage times) are copied from the run's own report files.
Each step runs separately so a failing step is recorded with its traceback instead of hiding the others.
"""
import argparse
import collections
import json
import os
import pathlib
import re
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from ai_detection_module.data import policy, progress, registry  # noqa: E402


def criterion(r):
    return re.sub(r"[\d.]+", "#", r.get("reject_reason") or r.get("pairing_note") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "data" / "colab_runs" / "phase2_run2_clean"))
    a = ap.parse_args()
    run = pathlib.Path(a.run_dir)
    work, out = run / "work", run / "reconstructed"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite (move it away first)")
    rep = lambda n: json.load(open(work / "reports" / f"{n}.json"))
    log = {"rebuilt": time.strftime("%Y-%m-%d %H:%M:%S"), "from": str(work), "steps": {}}
    PR = progress.Progress(str(work))
    ROWS, REJ = PR.gather("pair", "rows"), PR.gather("pair", "rejects")
    ROWS, dropped = registry.dedupe_authentic(ROWS)            # stage D does this before building N
    NROWS, NFAIL = PR.gather("nonai", "rows"), PR.gather("nonai", "rejects")
    FBROWS, FBFAIL = PR.gather("nonai_fallback", "rows"), PR.gather("nonai_fallback", "rejects")
    FROWS, FREJ = PR.gather("fclass", "rows"), PR.gather("fclass", "rejects")
    lama = rep("lama_audit")
    LROWS = PR.gather("lama", "rows") if lama.get("passed") else []
    ALL = ROWS + NROWS + FBROWS + LROWS + FROWS
    log["inputs"] = {"pair_rows": len(ROWS), "authentic_duplicates_dropped": dropped, "pair_rejects": len(REJ),
                     "nonai_rows": len(NROWS), "nonai_failures": len(NFAIL), "fallback_rows": len(FBROWS),
                     "fallback_failed": len(FBFAIL), "fclass_rows": len(FROWS), "fclass_rejects": len(FREJ),
                     "lama_rows": len(LROWS), "all_rows": len(ALL)}
    res = {}
    for name, fn in [("apply_decisions", lambda: policy.apply_decisions(ALL)),
                     ("frozen_test_guard", lambda: policy.frozen_test_guard(ALL)),
                     ("compare_to_run1", lambda: policy.compare_to_run1(ROWS + NROWS, REJ, NFAIL))]:
        try:
            res[name] = fn()
            log["steps"][name] = "ok"
        except Exception:
            log["steps"][name] = traceback.format_exc()
            res[name] = None
    P_ = [r for r in ROWS if r["image_class"] == "P"]
    try:
        report = {
            "generated": log["rebuilt"], "rebuilt_on_laptop_from_parts": True, "run_id": run.name.replace("phase2_", ""),
            "store": rep("backup_index").get("store"),
            "tgif": {"edited_seen": len(P_) + len([r for r in REJ if r["image_class"] == "P"]), "valid_pairs": len(P_),
                     "valid_by_path": dict(collections.Counter(r.get("validation_path") for r in P_)), "rejects": len(REJ),
                     "rejects_by_stage_criterion": {"|".join(map(str, k)): v for k, v in collections.Counter(
                         (r["split"], r.get("reject_stage"), r["variant"], criterion(r)) for r in REJ).items()},
                     "wrong_category_control_median_auc": float(np.median(
                         [r["wrong_category_mask_auc"] for r in P_ if r.get("wrong_category_mask_auc") is not None] or [np.nan])),
                     "wrong_category_control_n": sum(1 for r in P_ if r.get("wrong_category_mask_auc") is not None)},
            "class_distribution": {f"{s}|{c}": n for (s, c), n in collections.Counter((r["split"], r["image_class"]) for r in ALL).items()},
            "generator_distribution": {f"{s}|{g}": n for (s, g), n in collections.Counter(
                (r["split"], r["generator"]) for r in ALL if r["image_class"] in "PF").items()},
            "groups_per_split": {s: len({r["group_id"] for r in ALL if r["split"] == s}) for s in {r["split"] for r in ALL}},
            "nonai": {"made": len(NROWS), "failed": len(NFAIL), "fallback_set_made": len(FBROWS), "fallback_failed": len(FBFAIL)},
            "fclass": rep("fclass_report"), "f_shortcut_gate": rep("shortcuts").get("f_gate"), "lama": lama,
            "opensdi_partial_edit_type": {k: v for k, v in rep("opensdi_partial_edit_type").items() if k != "measurements"},
            "decisions": policy.load("decisions.json"), "decision_counts": res["apply_decisions"],
            "frozen_test_guard": res["frozen_test_guard"], "reproducibility_vs_run1": res["compare_to_run1"],
            "leakage": rep("leakage"), "stage_seconds": json.load(open(work / "stage_times.json")),
            "storage_GB": "not available (VM disk sizes are not in the saved state)"}
        log["steps"]["report"] = "ok"
    except Exception:
        log["steps"]["report"] = traceback.format_exc()
        report = None
    (out / "reports").mkdir(parents=True)
    (out / "manifests").mkdir()
    if report is not None:
        progress.atomic_write_json(str(out / "reports" / "phase2_colab_pilot_report.json"), report)
    for name, rows in [("phase2_colab_pilot_manifest", ALL), ("nonai_failures", NFAIL), ("nonai_fallback_set", FBROWS),
                       ("fclass_rejects", FREJ), ("rejects_all", REJ)]:
        progress.atomic_write_jsonl(str(out / "manifests" / f"{name}.jsonl"), rows)
    progress.atomic_write_json(str(out / "rebuild_log.json"), log)
    print(json.dumps(log, indent=1)[:4000])
    if report:
        print(json.dumps({k: report[k] for k in ("tgif", "class_distribution", "nonai", "f_shortcut_gate")}, indent=1, default=str)[:3000])
        print("guard:", {k: v for k, v in (report["frozen_test_guard"] or {}).items() if not k.endswith("examples")})
        print("vs run 1:", {k: v for k, v in (report["reproducibility_vs_run1"] or {}).items() if k not in ("examples", "note")})


if __name__ == "__main__":
    main()
