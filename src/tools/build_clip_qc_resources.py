"""R3-D23: build the frozen reference-caption set for the CLIP semantic QC (does not touch f2_selection.json).

    .venv\\Scripts\\python.exe tools\\build_clip_qc_resources.py
-> ai_detection_module/data/resources/clip_qc_null_captions.json
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_detection_module.data import clip_qc  # noqa: E402

RES = ROOT / "ai_detection_module" / "data" / "resources"
caps = json.load(open(ROOT / "data" / "external" / "coco" / "captions_train2017.json", encoding="utf-8"))
sel = json.load(open(RES / "f2_selection.json", encoding="utf-8"))
exclude = {int(r["coco_id"]) for r in sel["rows"]}
rows = clip_qc.null_captions(caps, exclude)
assert len(rows) == clip_qc.N_NULL and not ({r["coco_id"] for r in rows} & exclude)
out = {"version": clip_qc.VERSION, "salt": clip_qc.SALT, "n": len(rows),
       "source": "COCO train2017 captions (captions_train2017.json); photos NOT in the F2 selection (all 4,800 excluded)",
       "rule": "photos ordered by sha256(salt|id); one caption per photo by sha256(salt|cap|id) mod n_captions",
       "captions_sha256": clip_qc.captions_sha(rows), "rows": rows}
(RES / "clip_qc_null_captions.json").write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")
print("wrote", len(rows), "captions | sha", out["captions_sha256"][:16])
