"""Build the packaged Phase-2 resources from Colab run 1 (read-only input).

    .venv\\Scripts\\python.exe tools\\build_phase2_resources.py [run_dir]

Writes into ai_detection_module/data/resources/:
  opensdi_entire_index.json  OpenSDI ids needed to build class F without network scans:
                             train entire fake/real ids per shard; every OpenSDI_test id (held out)
  run1_reference.json        run 1's accepted rows, rejects, non-AI rows/failures (for the reproducibility comparison)
  frozen_test_split.json     the frozen test split = run 1's accepted TGIF testing rows (A, N, diffusion P); LaMa excluded
  decisions.json             the user's recorded decisions D1-D4 (2026-11-20)
"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "colab_runs", "phase2_run1_20261120", "phase2_work")
OUT = os.path.join(ROOT, "ai_detection_module", "data", "resources")
sys.path.insert(0, ROOT)
from ai_detection_module.data.opensdi import parse_key  # noqa: E402


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    # ---- OpenSDI index (streamed, one part file at a time)
    train = {"fake": {}, "real": {}}
    test_entire, test_partial, test_flat = set(), set(), set()
    d = os.path.join(RUN, "parts", "opensdi_scan", "rows")
    for fn in sorted(os.listdir(d)):
        for k in jl(os.path.join(d, fn)):
            k.update(parse_key(k["key"]))
            if k["repo"].endswith("_train") and k["type"] == "entire":
                train[k["cls"]][k["num"]] = k["shard"]
            elif k["repo"].endswith("_test"):
                {"entire": test_entire, "partial": test_partial}.get(k["type"], test_flat).add(k["num"])
    shards = sorted({s for c in train.values() for s in c.values()})
    idx = {"source": "Colab run 1 OpenSDI scan (all 122 shards), 2026-11-20",
           "note": "entire ids are COCO train2017 image ids (verified pixel-identical 4/4). Test ids are HELD OUT.",
           "train_entire_shards": shards,
           "train_entire": {c: {s: sorted(n for n, sh in train[c].items() if sh == s) for s in shards} for c in train},
           "test_entire_ids": sorted(test_entire), "test_unstructured_nums": sorted(test_flat),
           "counts": {"train_entire_fake": len(train["fake"]), "train_entire_real": len(train["real"]),
                      "train_entire_paired": len(set(train["fake"]) & set(train["real"])),
                      "test_entire_ids": len(test_entire), "test_unstructured": len(test_flat),
                      "train_entire_ids_in_test": len((set(train["fake"]) | set(train["real"])) & test_entire)}}
    json.dump(idx, open(os.path.join(OUT, "opensdi_entire_index.json"), "w"), separators=(",", ":"))
    print("opensdi index:", idx["counts"])

    # ---- run 1 reference
    M = jl(os.path.join(RUN, "manifests", "phase2_colab_pilot_manifest.jsonl"))
    R = jl(os.path.join(RUN, "manifests", "rejects_all.jsonl"))
    NF = []
    for fn in os.listdir(os.path.join(RUN, "parts", "nonai", "rejects")):
        NF += jl(os.path.join(RUN, "parts", "nonai", "rejects", fn))
    keep = ("sample_id", "split", "image_class", "variant", "edit_kind", "edit_family", "validation_path", "pixel_md5", "group_id")
    ref = {"run": "phase2_run1_20261120",
           "rows": [{k: r.get(k) for k in keep} for r in M if r["dataset"] == "tgif"],
           "rejects": [{"sample_id": r["sample_id"], "split": r["split"], "reject_stage": r.get("reject_stage"),
                        "reject_reason": r.get("reject_reason"), "verdict": (r.get("diagnostics") or {}).get("verdict")} for r in R],
           "nonai_failures": NF,
           "counts": dict(collections.Counter(f"{r['split']}|{r['image_class']}" for r in M))}
    json.dump(ref, open(os.path.join(OUT, "run1_reference.json"), "w"), separators=(",", ":"))
    print("run1 reference:", len(ref["rows"]), "rows,", len(ref["rejects"]), "rejects,", len(NF), "non-AI failures")

    # ---- frozen test split
    frozen = sorted(r["sample_id"] for r in M if r["dataset"] == "tgif" and r["split"] == "testing"
                    and r.get("edit_family") != "learned_inpainting")
    groups = sorted({r["group_id"] for r in M if r["dataset"] == "tgif" and r["split"] == "testing"})
    json.dump({"frozen": "2026-11-20", "source": "run 1 accepted TGIF testing rows (A, N, diffusion P); LaMa excluded",
               "change_policy": "no additions/removals without user approval; rows added later are flagged not_in_frozen_test",
               "sample_ids": frozen, "group_ids": groups},
              open(os.path.join(OUT, "frozen_test_split.json"), "w"), indent=0)
    print("frozen test:", len(frozen), "rows,", len(groups), "source photos")

    json.dump({
        "recorded": "2026-11-20",
        "D1": {"decision": "shift_corrected P rows: image-level labels accepted; EXCLUDED from pixel-level evaluation",
               "implemented_as": "row fields pixel_eval=False, pixel_eval_excluded_reason (labels unchanged)"},
        "D2": {"decision": "copy-move failures preserved; an explicitly recorded fallback set may be generated",
               "implemented_as": "separate stage/parts 'nonai_fallback', rows with fallback_set and method_fallback_from; original failure records untouched"},
        "D3": {"decision": "25 SDXL wine-glass rejects (and all other rejects) stay quarantined; no automatic relabelling"},
        "D4": {"decision": "expand training beyond the 178-photo pilot; size plan to be proposed first (docs/PHASE2_DATASET_SCALE_PLAN.md)"},
        "test_split": "frozen; not modified without approval",
        "lama": "excluded from accepted evaluation until the reference check passes (>= 30 dB)"},
        open(os.path.join(OUT, "decisions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
