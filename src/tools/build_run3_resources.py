"""Build the packaged run-3 resources (laptop, light):

    .venv\Scripts\python.exe tools\build_run3_resources.py

  resources/f2_selection.json     the deterministic F2 photo/caption/generator/seed/split list (full + pilot flags)
  resources/run3_models.json      pinned model revisions, licences, sizes, T4 compatibility assessment
  resources/run3_decisions.json   D1-D14 (+ new) with approval status as of 2026-11-21

Inputs: data/external/coco/captions_train2017.json (COCO, CC BY 4.0 annotations; fetched by HTTP range from the
official zip, CRC32-verified, provenance next to it), the packaged OpenSDI index and external id lists, and
run 2's OpenSDI scan parts (every number seen in OpenSDI is excluded).
"""
import glob
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_detection_module.data import fgen, fgen_select, opensdi  # noqa: E402

RES = ROOT / "ai_detection_module" / "data" / "resources"


def write_run1_n_quality():
    """Run 1's accepted non-AI quality minima (read-only from run 1's manifest): the reference used to
    screen the D2 fallback edits as training candidates (same invariant as validator criterion 2.3)."""
    m = ROOT / "data/colab_runs/phase2_run1_20261120/phase2_work/manifests/phase2_colab_pilot_manifest.jsonl"
    N = [json.loads(l) for l in open(m, encoding="utf-8") if '"image_class": "N"' in l]
    N = [r for r in N if r.get("image_class") == "N"]
    rec = {"source": str(m.relative_to(ROOT)).replace("\\", "/"), "n": len(N),
           "min_identical_out_mask": min(r["identical_out_mask"] for r in N),
           "min_changed_in_mask": min(r["changed_in_mask"] for r in N)}
    json.dump(rec, open(RES / "run1_n_quality.json", "w"), indent=1)
    return rec


def main():
    print("run1_n_quality:", write_run1_n_quality())
    caps_p = ROOT / "data" / "external" / "coco" / "captions_train2017.json"
    prov = json.load(open(str(caps_p) + ".provenance.json"))
    assert prov["crc32_ok"], "captions file failed its CRC check"
    caps = json.load(open(caps_p, encoding="utf-8"))
    index = json.load(open(RES / "opensdi_entire_index.json"))
    ext = json.load(open(RES / "external_ids.json"))
    nums = set()
    for f in glob.glob(str(ROOT / "data/colab_runs/phase2_run2_clean/work/parts/opensdi_scan/rows/*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            n = r.get("num") if "num" in r else opensdi.parse_key(r["key"])["num"]
            if n is not None:
                nums.add(int(n))
    excl = fgen_select.exclusion_sets(index, ext, nums)
    pool, why = fgen_select.eligible(caps, excl)
    rows = fgen_select.select(pool)
    sel = {"built": "2026-11-21", "salt": fgen_select.SALT, "captions_provenance": prov,
           "exclusion_set_sizes": {k: len(v) for k, v in excl.items()}, "pool_size": len(pool), "pool_filter_counts": why,
           "split_rule": fgen_select.SPLIT_RULE, "train_generators": fgen_select.TRAIN_GENERATORS,
           "heldout_generator": fgen_select.HELDOUT_GENERATOR, "summary": fgen_select.summary(rows),
           "note": "OpenSDI 'partial' numbers are Megalith-10M ids, not COCO ids; they are excluded anyway (conservative).",
           "rows": rows}
    json.dump(sel, open(RES / "f2_selection.json", "w"), indent=0)
    print(json.dumps({k: v for k, v in sel.items() if k != "rows"}, indent=1))

    hf = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
    models = {"checked": "2026-11-21 (Hugging Face API, model info + file tree)", "models": fgen.MODELS,
              "clip": {"repo": fgen.CLIP_REPO, "revision": fgen.CLIP_REVISION, "licence": "MIT (OpenAI CLIP)"},
              "excluded": {"stabilityai/stable-diffusion-2-1": "official repo no longer accessible (HTTP 401 on 2026-11-21)",
                           "runwayml/stable-diffusion-v1-5": "official repo withdrawn; OpenSDI covers SD1.5"},
              "download_GB_needed": {"sdxl_base_1_0": 6.95, "pixart_sigma_512": 2.44 + 19.05 + 0.33, "sd35_medium": 0.25 + 1.39 + 9.52 + 4.94 + 0.17,
                                     "flux1_schnell": 23.78 + 9.52 + 0.25 + 0.17},
              "t4_assessment": {
                  "sdxl_base_1_0": "fits: fp16 weights <= 5.1 GB per file; whole pipeline ~7 GB VRAM; VAE decodes in fp32 (force_upcast)",
                  "pixart_sigma_512": "fits with streaming: T5 is stored as fp32 shards of 10.0 and 9.1 GB (too large to load whole in 12.7 GB RAM) -> "
                                      "streamed tensor by tensor to fp16 on the GPU (9.5 GB); encode first, then free, then 0.6B transformer",
                  "sd35_medium": "fits: fp16 T5 shards 5.0/4.5 GB; encode with CLIP-L/G + T5 (~11 GB VRAM), free, then 2.5B transformer (4.9 GB); "
                                 "fp16 on T4 (no bf16) - NaN/black outputs are detected and recorded",
                  "flux1_schnell": "RISK: 12B transformer (23.8 GB bf16, shards up to 9.96 GB) cannot run in fp16 on 16 GB; streamed NF4 "
                                   "quantisation (~6.5 GB VRAM) keeps RAM at one tensor. Untested on a real T4 until the pilot; "
                                   "if it fails it is recorded, not silently replaced"},
              "hf_api_snapshot": hf}
    json.dump(models, open(RES / "run3_models.json", "w"), indent=1)
    print("wrote", RES / "f2_selection.json", RES / "run3_models.json")


if __name__ == "__main__":
    main()
