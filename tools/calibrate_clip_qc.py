"""R3-D23 calibration of the CLIP semantic QC on run 3 attempt 1 (laptop, CPU, read-only on the imported data).

    .venv\\Scripts\\python.exe tools\\calibrate_clip_qc.py

Groups
  valid_<gen>            attempt-1 SDXL (60) and SD3.5 (57 generated) images with their own prompts
  valid_real_source      the COCO source photos with the same prompts (their own captions) - CLIP sanity reference
  invalid_pixart_noise   the 11 attempt-1 PixArt images (visually pure noise) with their own prompts
  invalid_block_scramble each valid image cut into 16x16 blocks and shuffled (keeps colours/statistics, destroys content)
  invalid_gaussian_blob  blurred colour noise (seeded) resembling the PixArt failure, paired with the valid prompts
  random_pair_<gen>      each valid image paired with ANOTHER image's prompt (a derangement within its generator)
Outputs: ai_detection_module/data/resources/clip_qc_calibration.json (summary + per-image values),
         reports/CLIP_QC_CALIBRATION.md
"""
import glob
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

try:
    import truststore; truststore.inject_into_ssl()  # noqa: E702
except Exception:
    pass
from ai_detection_module.data import clip_qc, fgen, fgen_checks  # noqa: E402

RUN = ROOT / "data" / "colab_runs" / "phase2_run3_attempt1"
DS = RUN / "store" / "run3_validation" / "datasets"
RES = ROOT / "ai_detection_module" / "data" / "resources"
CACHE = ROOT / "data" / "external" / "hf_cache"

rows = [json.loads(l) for f in sorted(glob.glob(str(RUN / "work" / "parts" / "f2gen" / "rows" / "*.jsonl"))) for l in open(f, encoding="utf-8")]
F = sorted([r for r in rows if r["image_class"] == "F"], key=lambda r: (r["generator"], int(r["coco_id"])))
tars = {g: tarfile.open(DS / f"f2_pilot_{g}.tar") for g in ("sdxl_base_1_0", "sd35_medium", "pixart_sigma_512")}
src = tarfile.open(DS / "f2_pilot_sources.tar")


def from_tar(t, suffix):
    n = [m for m in t.getnames() if m.endswith(suffix)]
    assert len(n) == 1, (suffix, n)
    return np.asarray(Image.open(io.BytesIO(t.extractfile(n[0]).read())).convert("RGB"))


def master(r):
    return from_tar(tars[r["generator"]], "/" + r["master_path"].split("/")[-1])


def scramble(x, b=16, seed=0):
    H, W = (x.shape[0] // b) * b, (x.shape[1] // b) * b
    blocks = x[:H, :W].reshape(H // b, b, W // b, b, 3).swapaxes(1, 2).reshape(-1, b, b, 3)
    blocks = blocks[np.random.default_rng(seed).permutation(len(blocks))]
    return blocks.reshape(H // b, W // b, b, b, 3).swapaxes(1, 2).reshape(H, W, 3)


def blob(seed, h=480, w=640):
    import cv2
    r = np.random.default_rng(seed)
    x = cv2.resize(r.normal(0, 1, (h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    x = (x - x.min()) / (x.max() - x.min())
    return (np.clip((x - 0.5) * 2.5 + 0.5, 0, 1) * 255).astype(np.uint8)


def derange(n, seed):
    order = np.random.default_rng(seed).permutation(n); perm = np.empty(n, int)
    perm[order] = order[(np.arange(n) + 1) % n]
    return perm


t0 = time.time()
clip = fgen_checks.Clip(fgen.CLIP_REPO, fgen.CLIP_REVISION, device="cpu", cache_dir=str(CACHE))
NULL = json.load(open(RES / "clip_qc_null_captions.json", encoding="utf-8"))
assert clip_qc.captions_sha(NULL["rows"]) == NULL["captions_sha256"]
null = clip.texts([r["caption"] for r in NULL["rows"]])

groups, ids = {}, {}
for g, short in (("sdxl_base_1_0", "sdxl"), ("sd35_medium", "sd35")):
    rs = [r for r in F if r["generator"] == g]
    imgs = [master(r) for r in rs]
    ei, et = clip.images(imgs), clip.texts([r["prompt"] for r in rs])
    groups[f"valid_{short}"] = {"img": ei, "txt": et, "kind": "valid"}
    perm = derange(len(rs), seed=1)
    groups[f"random_pair_{short}"] = {"img": ei, "txt": et[perm], "kind": "random_pair"}
    groups[f"invalid_block_scramble_{short}"] = {"img": clip.images([scramble(x, seed=i) for i, x in enumerate(imgs)]), "txt": et, "kind": "invalid"}
    ids[f"valid_{short}"] = ids[f"random_pair_{short}"] = ids[f"invalid_block_scramble_{short}"] = [r["sample_id"] for r in rs]
    if g == "sdxl_base_1_0":
        groups["invalid_gaussian_blob"] = {"img": clip.images([blob(1000 + i) for i in range(len(rs))]), "txt": et, "kind": "invalid"}
        ids["invalid_gaussian_blob"] = [f"blob_seed_{1000 + i}" for i in range(len(rs))]
    del imgs
vs = [r for r in F if r["generator"] in ("sdxl_base_1_0", "sd35_medium")]
groups["valid_real_source"] = {"img": clip.images([from_tar(src, f"{int(r['coco_id']):012d}.jpg") for r in vs]),
                               "txt": clip.texts([r["prompt"] for r in vs]), "kind": "valid_reference"}
ids["valid_real_source"] = [f"coco:{r['coco_id']}" for r in vs]
px = [r for r in F if r["generator"] == "pixart_sigma_512"]
groups["invalid_pixart_noise"] = {"img": clip.images([master(r) for r in px]), "txt": clip.texts([r["prompt"] for r in px]), "kind": "invalid"}
ids["invalid_pixart_noise"] = [r["sample_id"] for r in px]

cal = clip_qc.calibrate(groups, null)
per_image = {name: [{"id": i, **{k: round(float(v[j]), 5) for k, v in clip_qc.scores(g["img"], g["txt"], null).items()}}
                    for j, i in enumerate(ids[name])] for name, g in groups.items()}
out = {"version": clip_qc.VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
       "clip": {"repo": fgen.CLIP_REPO, "revision": fgen.CLIP_REVISION, "device": "cpu"},
       "null_captions": {"n": NULL["n"], "sha256": NULL["captions_sha256"]},
       "data": {"run": "run3_validation attempt 1 (imported read-only)", "image_used": "source-size PNG master (as G3)",
                "work_state_sha256": json.load(open(RUN / "import_record.json"))["work_state_gpu.tar"]},
       "note": ("The valid groups are presumed valid (visual spot checks + CLIP medians far above baseline); an image that genuinely "
                "fails its prompt would count here as a 'false' rejection, so the valid fail rate is an upper bound on false rejection."),
       **cal, "per_image": per_image, "seconds": round(time.time() - t0, 1)}
(RES / "clip_qc_calibration.json").write_text(json.dumps(out, indent=0), encoding="utf-8")

# ------------- markdown summary
L = ["# R3-D23 CLIP semantic QC: calibration on run 3 attempt 1", "",
     f"Version `{clip_qc.VERSION}`; CLIP {fgen.CLIP_REPO}@{fgen.CLIP_REVISION[:10]}; {NULL['n']} reference captions (sha {NULL['captions_sha256'][:16]}).",
     "Statistic: per-image permutation p-value of the own prompt against the reference captions (see `data/clip_qc.py`).",
     "Cells = fraction of images that **fail** (p > alpha). Valid: false-rejection rate (upper bound). Invalid: detection rate. "
     "Random pair: 1 - false-acceptance rate.", "",
     "| group | kind | n | median s_own | median p | " + " | ".join(f"a={a}" for a in cal["alphas"]) + " |",
     "|---|---|---|---|---|" + "---|" * len(cal["alphas"])]
for name, g in cal["groups"].items():
    L.append(f"| {name} | {g['kind']} | {g['n']} | {g['s_own']['median']} | {g['p']['median']} | " +
             " | ".join(f"{g['fail_rate'][str(a)]:.3f}" for a in cal["alphas"]) + " |")
(ROOT / "reports" / "CLIP_QC_CALIBRATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L)); print("seconds", out["seconds"])
