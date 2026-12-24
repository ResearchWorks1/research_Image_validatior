"""F2 derivation and semantic checks: is each generated image (a) genuinely generated, not derived from its
source photo, and (b) about the same content as its caption / source (intended), compared with random pairs?

Methodology (pairs = generated F2 image and its own source photo, both at source size)
  * Structural similarity (derivation evidence):
      ncc64   normalised cross-correlation of 64x64 greyscale thumbnails (approved rule: >= 0.60 -> reject,
              the same rule used for OpenSDI in fclass.verify_pair)
      ssim256 SSIM of 256x256 greyscale (skimage)               - reported, no approved threshold
      phash   Hamming distance of 64-bit DCT perceptual hashes  - reported, no approved threshold
  * Semantic similarity (CLIP ViT-B/32, pinned revision):
      clip_img   cosine(image embedding F2, image embedding source)
      clip_txt_F cosine(caption, F2) and clip_txt_A cosine(caption, source)
  * Baseline: every metric is also computed for mismatched pairs (F2_i vs source_j, j a fixed permutation),
    so "high" and "low" are judged against chance, not absolute numbers.
  * Review sheets: the 10 most structurally similar pairs (by SSIM) are saved side by side for human review.
Outputs: per-pair metrics, summary distributions, rejects (NCC rule), review sheet paths.
Interpretation: high clip_img with low ncc/ssim = same content, independently drawn (expected for
text-to-image). High ncc/ssim/low phash distance = possible derivation (img2img-like), flagged.
"""
from __future__ import annotations
import os

import cv2
import numpy as np
from PIL import Image

NCC_MAX = 0.60


def _grey(rgb, side):
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)


def ncc64(a, b):
    x, y = _grey(a, 64), _grey(b, 64)
    x -= x.mean(); y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def ssim256(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(_grey(a, 256), _grey(b, 256), data_range=255.0))


def phash(rgb):
    g = _grey(rgb, 32).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return (d[1:] > np.median(d[1:])).astype(np.uint8)          # 63 bits (DC excluded)


def phash_dist(a, b):
    return int((phash(a) != phash(b)).sum())


class Clip:
    """CLIP ViT-B/32 via transformers (pinned). device 'cuda' or 'cpu'."""
    def __init__(self, repo, revision, device="cpu", model=None, processor=None, cache_dir=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = model or CLIPModel.from_pretrained(repo, revision=revision, cache_dir=cache_dir).to(device).eval()
        self.proc = processor or CLIPProcessor.from_pretrained(repo, revision=revision, cache_dir=cache_dir)
        self.torch = torch

    def _norm(self, v):
        if not isinstance(v, self.torch.Tensor):                 # newer transformers may return an output object
            v = getattr(v, "pooler_output", None) if getattr(v, "pooler_output", None) is not None else v[0]
        return v / v.norm(dim=-1, keepdim=True)

    def images(self, rgbs, bs=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(rgbs), bs):
                x = self.proc(images=[Image.fromarray(r) for r in rgbs[i:i + bs]], return_tensors="pt").to(self.device)
                out.append(self._norm(self.model.get_image_features(**x)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))

    def texts(self, txts, bs=64):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(txts), bs):
                x = self.proc(text=txts[i:i + bs], return_tensors="pt", padding=True, truncation=True).to(self.device)
                out.append(self._norm(self.model.get_text_features(**x)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))


def _summ(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "min": round(float(v.min()), 4), "p5": round(float(np.percentile(v, 5)), 4),
            "median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(v.max()), 4)}


def check_pairs(pairs, base, clip=None, review_dir=None, perm_seed=0, qc=None):
    """pairs: list of (F row, A row). Returns (per-pair list, summary, rejects).
    qc = {"null": reference-caption embeddings, "alpha": a, "mode": "flag"|"enforce"} adds the R3-D23 CLIP semantic QC
    fields per pair (clip_qc.apply). QC failures are NOT added to `rej` here; the caller applies the mode."""
    load = lambda r, k="image_path": np.asarray(Image.open(os.path.join(base, r[k])).convert("RGB"))
    F = [load(f, "master_path" if f.get("master_path") else "image_path") for f, _ in pairs]
    A = [load(a) for _, a in pairs]
    n = len(pairs)
    perm = np.arange(n)
    if n > 1:                                                   # random derangement: never compare a pair with itself
        order = np.random.default_rng(perm_seed).permutation(n)
        perm[order] = order[(np.arange(n) + 1) % n]
    per, rej = [], []
    if clip is not None and n:
        eF, eA = clip.images(F), clip.images(A)
        eT = clip.texts([f["prompt"] for f, _ in pairs])
        if qc is not None:
            from . import clip_qc
            QC = clip_qc.apply(eF, eT, qc["null"], qc["alpha"], qc.get("mode", "flag"))
    for i, (f, a) in enumerate(pairs):
        j = int(perm[i])
        m = {"sample_id": f["sample_id"], "generator": f.get("generator"), "split": f.get("split"),
             "ncc64": round(ncc64(F[i], A[i]), 4), "ssim256": round(ssim256(F[i], A[i]), 4), "phash_dist": phash_dist(F[i], A[i]),
             "baseline_ncc64": round(ncc64(F[i], A[j]), 4), "baseline_ssim256": round(ssim256(F[i], A[j]), 4),
             "baseline_phash_dist": phash_dist(F[i], A[j])}
        if clip is not None:
            m.update(clip_img=round(float(eF[i] @ eA[i]), 4), baseline_clip_img=round(float(eF[i] @ eA[j]), 4),
                     clip_txt_F=round(float(eT[i] @ eF[i]), 4), clip_txt_A=round(float(eT[i] @ eA[i]), 4),
                     baseline_clip_txt_F=round(float(eT[j] @ eF[i]), 4))
            if qc is not None:
                m.update(QC[i])
        per.append(m)
        if m["ncc64"] >= NCC_MAX:
            rej.append({"sample_id": f["sample_id"], "stage": "source_relation",
                        "reason": f"generated image correlates with its source photo (NCC {m['ncc64']} >= {NCC_MAX})", **m})
    keys = [k for k in (per[0] if per else {}) if k not in ("sample_id", "generator", "split") and not isinstance(per[0][k], (str, bool))
            and k not in ("clip_qc_alpha",)]
    summ = {"n_pairs": n, "metrics": {k: _summ([p[k] for p in per]) for k in keys}}
    by_gen = {}
    for g in sorted({p["generator"] for p in per}):
        by_gen[g] = {k: _summ([p[k] for p in per if p["generator"] == g]) for k in keys}
    summ["by_generator"] = by_gen
    if review_dir and per:
        os.makedirs(review_dir, exist_ok=True)
        top = sorted(range(n), key=lambda i: -per[i]["ssim256"])[:10]
        sheets = []
        for i in top:
            h = 256
            fa = [cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in (A[i], F[i])]
            sheet = np.concatenate(fa, 1)
            p = os.path.join(review_dir, f"{os.path.basename(pairs[i][0]['sample_id'])}__{pairs[i][0].get('generator')}__review.jpg")
            Image.fromarray(sheet).save(p, quality=90)
            sheets.append({"path": p, **per[i]})
        summ["review_sheets_top_ssim"] = sheets
        if qc is not None and clip is not None:          # R3-D23: per generator, the 3 pairs that match their prompt least
            qs = []
            for g in sorted({p["generator"] for p in per}):
                idx = sorted([i for i in range(n) if per[i]["generator"] == g], key=lambda i: -per[i]["clip_qc_p"])[:3]
                for i in idx:
                    h = 256
                    sheet = np.concatenate([cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in (A[i], F[i])], 1)
                    p = os.path.join(review_dir, f"{os.path.basename(pairs[i][0]['sample_id'])}__{g}__qc_review.jpg")
                    Image.fromarray(sheet).save(p, quality=90)
                    qs.append({"path": p, "prompt": pairs[i][0].get("prompt"), **per[i]})
            summ["review_sheets_lowest_clip_qc"] = qs
    return per, summ, rej
