"""R3-D23: CLIP semantic quality control for class F images (separate from, and in addition to, every existing
acceptance rule; no existing rule or threshold is changed).

Why: run 3 attempt 1 produced 11 PixArt images that were pure colour noise. They passed every existing check
(finite, not near-uniform, not derived from the source). A generated image must show its prompt's content.

Statistic (no fixed cosine threshold): a per-image permutation test.
  * s_own  = cosine(CLIP image embedding, CLIP text embedding of the image's OWN prompt)
  * s_null = cosine(same image, each of M reference captions) - M = 1,000 COCO train2017 captions of photos
             that are not in the F2 selection, frozen in resources/clip_qc_null_captions.json (sha256 recorded)
  * p      = (1 + #{s_null >= s_own}) / (M + 1)   - "how often does an unrelated caption fit this image at
             least as well as its own prompt?"  Small p = the image shows its prompt.
  * z      = (s_own - mean(s_null)) / std(s_null)  (reported only)
  Each image is compared with ITSELF under unrelated captions, so model- and style-specific CLIP offsets
  (e.g. one generator's images having generally lower cosines) cancel out.
Decision: fail if p > alpha. alpha is a significance level (the rate at which an image paired with an
unrelated caption would still pass). It is chosen from the calibration (valid generated images, invalid/noise
images, random image-prompt pairs) and recorded with the calibration data in resources/clip_qc.json.
Mode: 'flag' (record only) until the user approves alpha and enforcement; 'enforce' = reject (stage 'semantic_qc').
"""
from __future__ import annotations
import hashlib
import json

import numpy as np

VERSION = "clip_qc_v1"
SALT = "aawf_clipqc_v1"
N_NULL = 1000


def null_captions(captions, exclude_ids, n=N_NULL, salt=SALT):
    """Deterministic reference captions: photos ordered by sha256(salt|id), skipping excluded ids; one caption
    per photo chosen by hash. captions = COCO captions json (dict with 'annotations')."""
    by = {}
    for a in captions["annotations"]:
        by.setdefault(int(a["image_id"]), []).append((int(a["id"]), a["caption"].strip()))
    ex = {int(i) for i in exclude_ids}
    ids = sorted((i for i in by if i not in ex), key=lambda i: hashlib.sha256(f"{salt}|{i}".encode()).hexdigest())[:n]
    out = []
    for i in ids:
        caps = sorted(by[i])
        k = int(hashlib.sha256(f"{salt}|cap|{i}".encode()).hexdigest(), 16) % len(caps)
        out.append({"coco_id": i, "caption": caps[k][1]})
    return out


def captions_sha(rows):
    return hashlib.sha256(json.dumps([r["caption"] for r in rows], ensure_ascii=False).encode()).hexdigest()


def scores(img, own, null):
    """img (n,d), own (n,d): L2-normalised embeddings of each image and its own prompt; null (m,d) reference captions.
    -> dict of arrays s_own, p, z."""
    img, own, null = (np.asarray(x, np.float64) for x in (img, own, null))
    s_own = (img * own).sum(1)
    s_null = img @ null.T                                              # (n, m)
    p = (1 + (s_null >= s_own[:, None]).sum(1)) / (null.shape[0] + 1)
    sd = s_null.std(1)
    z = (s_own - s_null.mean(1)) / np.where(sd > 0, sd, np.nan)
    return {"s_own": s_own, "p": p, "z": z}


def decide(p, alpha):
    return np.asarray(p) <= alpha


def _q(v):
    v = np.asarray(v, float)
    return {"min": round(float(v.min()), 4), "p5": round(float(np.percentile(v, 5)), 4), "median": round(float(np.median(v)), 4),
            "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(v.max()), 4)} if len(v) else None


def calibrate(groups, null, alphas=(0.001, 0.005, 0.01, 0.02, 0.05, 0.10)):
    """groups: {name: {"img": (n,d), "txt": (n,d), "kind": "valid"|"invalid"|"random_pair"}}.
    For each group and alpha: fraction FAILING the criterion. For 'valid' groups that is the false-rejection
    rate; for 'invalid' groups the detection rate; for 'random_pair' groups 1 - (false acceptance)."""
    out = {"alphas": list(alphas), "groups": {}}
    for name, g in groups.items():
        sc = scores(g["img"], g["txt"], null)
        out["groups"][name] = {"kind": g["kind"], "n": int(len(sc["p"])), "s_own": _q(sc["s_own"]), "z": _q(sc["z"]),
                               "p": _q(sc["p"]),
                               "fail_rate": {str(a): round(float(np.mean(~decide(sc["p"], a))), 4) for a in alphas},
                               "n_fail": {str(a): int(np.sum(~decide(sc["p"], a))) for a in alphas}}
    return out


def apply(img, own, null, alpha, mode="flag"):
    """-> list of per-image dicts {clip_qc_version, p, z, s_own, passed, mode}."""
    sc = scores(img, own, null)
    ok = decide(sc["p"], alpha)
    return [{"clip_qc_version": VERSION, "clip_qc_p": round(float(sc["p"][i]), 5), "clip_qc_z": round(float(sc["z"][i]), 3),
             "clip_qc_s_own": round(float(sc["s_own"][i]), 4), "clip_qc_alpha": alpha, "clip_qc_mode": mode,
             "clip_qc_passed": bool(ok[i])} for i in range(len(ok))]
