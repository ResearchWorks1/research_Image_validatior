"""R3-D8: CPU-only shortcut-mitigation investigation on the run-3 F2 pilot (EXPLORATORY PILOT).

Design: docs/PHASE2_R3D8_MITIGATION_DESIGN.md (v2). Everything that decides an outcome is fixed in CONFIG before any
result is seen; the notebook writes CONFIG (and its sha256) first and refuses to run with a different one.

Pipeline per image (what a model would see):  load -> probe.matched tile (per-image seed) -> P ops -> [A ops] -> measure
  P ops = preprocessing applied in training AND inference;  A ops = training-only augmentation (each with p = 0.5).
  Fit view = P+A (training);  score view = P only (inference).  A-only arms are therefore scored on UNTREATED images.
Every op is class-independent: its random draws depend on (arm, seed, sample_id), never on the label.
Original images are never modified: all treatments run in memory on copies.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os

import cv2
import numpy as np
from PIL import Image

from ai_detection_module.data import probe

EXPERIMENT_VERSION = "r3d8_v1"
TRAIN_GENS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"]
HELDOUT = "flux1_schnell"
GATE = 0.65                                               # approved, unchanged
SEEDS = [0, 1, 2]
P_AUG = 0.5
OP_ORDER = ["downscale", "colour_norm", "colour_jitter", "blur", "noise_floor", "noise", "jpeg", "loader"]
STOCHASTIC_OPS = {"colour_jitter", "noise_floor", "noise", "jpeg", "loader"}
COLOUR_NORM = {"grey_world": True, "lum_mean": 0.45, "lum_std": 0.22, "sat_mean": 0.30}
RESERVED_HELDOUT = {"blur_sigma_min": 1.0, "formats": ["webp"], "chains": ["social_chain"],
                    "source": "ai_detection_module/data/loader.py AugConfig.held_out (never used in training)"}
PROBE_R_FEATURES = ["res_std_s1", "res_std_s2", "res_std_s4", "res_kurt_s1", "res_kurt_s2", "res_kurt_s4", "spec_slope",
                    "pow_band_0_0125", "pow_band_0125_025", "pow_band_025_05", "pow_band_05_1", "noise_sigma_immerkaer",
                    "grad_p50", "grad_p90", "grad_p99", "chroma_res_std"]
LEP_FEATURES = ["noise_sigma", "lap_var_log", "hf_ratio", "res_kurt", "ela_mean"]


def _op(name, **kw):
    return {"op": name, **kw}


def _arms():
    A = [{"id": "B0", "p": [], "a": [], "family": "baseline"},
         {"id": "L0-A", "p": [], "a": [_op("loader")], "family": "existing training loader (reference)"}]
    for s in (1, 2, 4, 8):
        A.append({"id": f"N{s}-P", "p": [_op("noise", sigma=s)], "a": [], "family": "gaussian noise"})
        A.append({"id": f"N{s}-A", "p": [], "a": [_op("noise", sigma=s)], "family": "gaussian noise"})
    for t in (2, 4, 6):
        A.append({"id": f"NF{t}-P", "p": [_op("noise_floor", target=t)], "a": [], "family": "noise-floor normalisation"})
    for b in (0.4, 0.8):
        A.append({"id": f"B{b}-P", "p": [_op("blur", sigma=b)], "a": [], "family": "gaussian blur"})
        A.append({"id": f"B{b}-A", "p": [], "a": [_op("blur", sigma=b)], "family": "gaussian blur"})
    for k in (0.75, 0.5, 0.33):
        A.append({"id": f"D{k}-P", "p": [_op("downscale", factor=k)], "a": [], "family": "downscale"})
    for d in (0.1, 0.2, 0.4):
        A.append({"id": f"CJ{d}-A", "p": [], "a": [_op("colour_jitter", delta=d)], "family": "colour jitter"})
    A.append({"id": "CN-P", "p": [_op("colour_norm")], "a": [], "family": "colour normalisation"})
    for lo, hi in ((50, 70), (30, 50)):
        A.append({"id": f"Q{lo}-{hi}-P", "p": [_op("jpeg", q_lo=lo, q_hi=hi)], "a": [], "family": "stronger JPEG"})
        A.append({"id": f"Q{lo}-{hi}-A", "p": [], "a": [_op("jpeg", q_lo=lo, q_hi=hi)], "family": "stronger JPEG"})
    A.append({"id": "K1-P", "p": [_op("downscale", factor=0.5), _op("noise_floor", target=4)], "a": [], "family": "combination"})
    A.append({"id": "K2-P", "p": [_op("downscale", factor=0.5), _op("colour_norm"), _op("noise_floor", target=4)], "a": [],
              "family": "combination"})
    A.append({"id": "K3-PA", "p": [_op("noise_floor", target=4)], "a": [_op("colour_jitter", delta=0.2)], "family": "combination"})
    A.append({"id": "K4-A", "p": [], "a": [_op("colour_jitter", delta=0.2), _op("blur", sigma=0.4), _op("noise", sigma=2)],
              "family": "combination"})
    for a in A:
        ops = a["p"] + a["a"]
        a["kind"] = "baseline" if not ops else ("P" if not a["a"] else "A" if not a["p"] else "P+A")
        a["stochastic"] = bool(a["a"]) or any(o["op"] in STOCHASTIC_OPS for o in ops)
        a["seeds"] = SEEDS if a["stochastic"] else [0]
        a["n_ops"] = len(ops)
    return A


ARMS = _arms()
ARM = {a["id"]: a for a in ARMS}

CONFIG = {
    "experiment": "R3-D8 CPU-only shortcut-mitigation investigation", "version": EXPERIMENT_VERSION,
    "status": "EXPLORATORY PILOT: a pass here is NOT decision-grade acceptance; any treatment must be re-confirmed on "
              "decision-grade (non-pilot) data after a separate CP2 approval",
    "approved_by_user": "2026-11-25 (design v1 + corrections 1-12)",
    "gate": {"threshold": GATE, "policy": "matched", "probe": "probe-10 (probe.FEATURES), pooled training generators",
             "changed": False},
    "reproduction_target": {"source": "run3_validation work_state_cpu.tar reports/f2_shortcuts_pilot.json (H3, Colab)",
                            "tolerance": 0.005, "pooled_auc": 0.8345,
                            "single_feature_auc": {"jpeg_grid": 0.5718, "lap_var_log": 0.7624, "hf_ratio": 0.8171, "sat_mean": 0.5329,
                                                   "val_mean": 0.5972, "val_std": 0.5216},
                            "per_generator": {"sdxl_base_1_0": 0.9253, "pixart_sigma_512": 0.8555, "sd35_medium": 0.787},
                            "role": "reproducibility check only; stops the notebook if not met; never a selection input"},
    "partitions": {
        "S_selection": {"split": "training", "generators": TRAIN_GENS, "expected_pairs": 119},
        "C_confirmation": {"split": "validation", "generators": TRAIN_GENS, "expected_pairs": 28, "opened": "once, after the lock"},
        "T_untouched": {"split": "testing_candidate", "generators": TRAIN_GENS, "pairs": 28, "use": "none"},
        "X_flux": {"generator": HELDOUT, "expected_pairs": 55, "use": "exploratory report after the lock; never in any rule"}},
    "inputs": "F2 = stored E1 JPEG (image_path); A = original COCO source JPEG; rows from manifests/f2_pilot_manifest.jsonl",
    "matched": {"function": "ai_detection_module.data.probe.matched (side 512, JPEG q U[70,95])",
                "rng": "np.random.default_rng(seed_of('matched', sample_id, 0)) per image (paired across arms)"},
    "seed_of": "int(sha256('r3d8|' + '|'.join(parts))[:16], 16) % 2**63",
    "op_rng": "P ops: rng(seed_of(arm, seed, sample_id, 'p')); A ops: rng(seed_of(arm, seed, sample_id, 'a'))",
    "seeds": SEEDS, "p_augment": P_AUG, "op_order": OP_ORDER, "colour_norm": COLOUR_NORM,
    "reserved_heldout_conditions": RESERVED_HELDOUT,
    "op_definitions": {
        "downscale": "cv2.resize INTER_AREA to round(w*k) x round(h*k); the model sees the smaller tile",
        "colour_norm": "grey-world per-channel gain; HSV saturation scaled to mean 0.30; then luminance (BT.601) affine to mean 0.45, std 0.22 (last; holds up to clipping)",
        "colour_jitter": "factors b, c, s ~ U[1-d, 1+d]: brightness x b; contrast about mean luminance x c; saturation (blend with grey) x s",
        "blur": "cv2.GaussianBlur(sigma), kernel from sigma",
        "noise_floor": "sigma_add = sqrt(max(target^2 - immerkaer(grey)^2, 0)); add ACHROMATIC N(0, sigma_add) per pixel (same value in R, G, B) so the grey-level noise reaches the target",
        "noise": "add N(0, sigma) per pixel and channel; round; clip 0..255",
        "jpeg": "PIL JPEG re-encode at q ~ U{q_lo..q_hi}, 4:2:0",
        "loader": "ai_detection_module.data.loader.augment(AugConfig()) (resize 0.5-1.5, JPEG 60-100, blur <= 0.8); always applied (own probabilities)"},
    "arms": ARMS,
    "probe10_features": probe.FEATURES,
    "probeR_features": PROBE_R_FEATURES,
    "probeR_definition": "grey float; KV 5x5 SRM residual (/12) std and excess kurtosis at scales 1, 1/2, 1/4 (INTER_AREA); "
                         "radial power spectrum (r normalised to the corner): log-log slope over r in (0.02, 0.9] (64 bins) and "
                         "power share in bands [0,.125), [.125,.25), [.25,.5), [.5,1]; Immerkaer noise sigma; Sobel gradient "
                         "magnitude p50/p90/p99; mean Laplacian std of Cr and Cb",
    "probeC": {"model": "openai/clip-vit-base-patch32", "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
               "probe": "L2-normalised image embedding -> StandardScaler + LogisticRegression(max_iter=2000), same CV"},
    "statistics": {"model": "StandardScaler + LogisticRegression(max_iter=2000) (probe._model)",
                   "cv": "GroupKFold(5) by source photo; out-of-fold scores; A arms: fit on fit view, score on score view",
                   "bootstrap": {"B": 2000, "seed": 0, "unit": "source photo (pair moves together)",
                                 "paired": "same resamples for every arm of a set"},
                   "ci": "95 % percentile",
                   "test_A2": "one-sided paired bootstrap p = (1 + #{AUC_arm - AUC_B0 >= 0}) / (B + 1); stochastic arms: "
                              "p = max over seeds (intersection-union); Holm-Bonferroni over all non-baseline arms, alpha 0.05"},
    "criteria_selection_S": {
        "A1": "probe-10 pooled AUC <= 0.65 in every seed (approved gate, point estimate)",
        "A2": "Holm-adjusted one-sided p < 0.05 for AUC reduction vs B0",
        "A4": "median CLIP image-image cosine (treated vs untreated) >= 0.95 AND mean caption-score change >= -0.01, every seed "
              "(provisional pilot criterion, approved 2026-11-25)",
        "A5": "probe-C AUC >= B0 probe-C AUC - 0.05, every seed (provisional, approved)",
        "A6": "deployable by construction: P (train + inference) or A (scored on untreated images)",
        "A7": "per generator: 95 % CI lower bound of probe-10 AUC <= 0.65 for every training generator, every seed "
              "(no generator significantly above the gate; a pooled pass may not hide a generator shortcut)",
        "A8": "local-edit evidence (LEP, AI-edited TGIF): AUC drop <= 0.05 for all images AND for small regions (mask < 10 %), "
              "every seed; arms without P ops pass (inference view untouched). PROVISIONAL, added 2026-11-25 for correction 9: "
              "you may change or drop it before the Colab run"},
    "semantic_metric_population": "images to which the policy applied at least one op (P arms: all; A arms: images whose coin "
                                  "flips applied an op), fit view vs untreated tile; downscaled views are compared after INTER_CUBIC "
                                  "upsampling to the tile size",
    "choice_rule": "among candidates: highest PSNR (from the mean MSE over treated images, mean over seeds); ties (< 0.01 dB): "
                   "fewest ops, then arm order",
    "lock": "selection_frozen.json written before probe-R, validation or FLUX results are opened; never overwritten with different content",
    "veto_after_lock": "probe-R (independent, computed in the same pass but sealed: never read before the lock) pooled AUC <= 0.65 "
                       "in every seed for the locked arm. A veto ends the investigation with 'no accepted treatment' (no fallback to "
                       "another arm: that would be tuning on probe-R)",
    "confirmation_C": {"primary": "probe-10 fitted on S (fit view) and scored on C (score view); 95 % CI over C pairs",
                       "secondary": "within-C out-of-fold AUC; probe-R (fit S, score C); probe-C; per generator (report only)",
                       "rule": "CONFIRMED: primary point <= 0.65 AND probe-R (fit S, score C) <= 0.65 in every seed; "
                               "NOT CONFIRMED: some seed's primary 95 % CI lower bound > 0.65; INCONCLUSIVE otherwise. "
                               "Reported as is; never used to re-choose"},
    "flux_exploratory": "after the lock: B0 and the locked arm; within-FLUX OOF probe-10 (CI), probe-10 and probe-C fitted on S "
                        "and scored on FLUX. Never used for any rule",
    "lep": {"data": "TGIF training split edited images (run 2 pair rows, class P) with their masks; never testing/validation; "
                    "never a frozen-test-split group",
            "variants_ai": ["sd2-sp", "sd2-fr", "sdxl-fr"], "variants_non_ai": ["ps-sp"], "per_variant": 40,
            "selection": "per variant: one row per photo (lowest sha256('r3d8|lep|'+sample_id)), first 40 photos in that order",
            "pipeline": "resize to 512x512 (INTER_AREA down / INTER_CUBIC up; mask nearest), JPEG q ~ U{70..95} "
                        "(seed_of('lep_jpeg', sample_id)), then the arm's P ops (inference view)",
            "patches": "16 x 16 grid; label 1 if mask fraction >= 0.5, 0 if 0, else dropped; features LEP_FEATURES minus the "
                       "image median of each feature (patch inconsistency)",
            "probe": "same model; GroupKFold(5) by image; OOF AUC; 95 % CI over images (B 2000); small regions = images with "
                     "mask_area < 0.10",
            "diagnostics": "patch noise inconsistency |median sigma(edited) - median sigma(clean)| / median sigma(clean); ELA "
                           "map correlation; pHash distance (63 bit); SSIM; PSNR"},
    "deployment": "a locked P treatment would apply ONLY to the AI-indicator branch's input; localisation, ELA, pHash and "
                  "ownership-verification branches keep untreated images unless separate evidence supports otherwise",
}


def config_json():
    return json.dumps(CONFIG, indent=1, sort_keys=True, default=str)


def config_sha256():
    return hashlib.sha256(config_json().encode()).hexdigest()


def validate_config(cfg=CONFIG):
    """Refuse grids that would touch the reserved held-out robustness conditions or break the fixed op order."""
    for a in cfg["arms"]:
        for part in ("p", "a"):
            names = [o["op"] for o in a[part]]
            assert names == sorted(names, key=OP_ORDER.index), f"{a['id']}: ops out of the fixed order"
        for o in a["p"] + a["a"]:
            assert o["op"] in OP_ORDER, o
            if o["op"] == "blur":
                assert o["sigma"] < RESERVED_HELDOUT["blur_sigma_min"], f"{a['id']}: blur >= 1.0 is a reserved held-out condition"
    assert cfg["gate"]["threshold"] == 0.65 and not cfg["gate"]["changed"]
    return True


# ------------------------------------------------------------------------------------------------ seeds
def seed_of(*parts) -> int:
    return int(hashlib.sha256(("r3d8|" + "|".join(map(str, parts))).encode()).hexdigest()[:16], 16) % (2 ** 63)


def rng_of(*parts):
    return np.random.default_rng(seed_of(*parts))


# ------------------------------------------------------------------------------------------------ ops
KV = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0
_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) if img.ndim == 3 else img.astype(np.float64)


def immerkaer(g):
    """Immerkaer (1996) fast noise variance estimate -> sigma (8-bit units)."""
    g = np.asarray(g, np.float64)
    H, W = g.shape
    if H < 3 or W < 3:
        return 0.0
    c = cv2.filter2D(g, cv2.CV_64F, _IMM, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(np.abs(c).sum() * math.sqrt(math.pi / 2) / (6.0 * (W - 2) * (H - 2)))


def _clip8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _lum(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def op_downscale(img, factor, rng=None):
    h, w = img.shape[:2]
    return cv2.resize(img, (max(16, int(round(w * factor))), max(16, int(round(h * factor)))), interpolation=cv2.INTER_AREA)


def op_colour_norm(img, rng=None, p=COLOUR_NORM):
    """grey-world gain -> HSV saturation scaled to mean sat_mean -> luminance affine to (lum_mean, lum_std) LAST, so the
    luminance targets hold up to clipping; saturation is approximate after the luminance step."""
    x = img.astype(np.float64)
    m = x.reshape(-1, 3).mean(0)
    x = np.clip(x * (m.mean() / (m + 1e-6)), 0, 255)
    hsv = cv2.cvtColor(_clip8(x), cv2.COLOR_RGB2HSV).astype(np.float64)
    sm = hsv[..., 1].mean() / 255
    if sm > 1e-3:
        hsv[..., 1] = np.clip(hsv[..., 1] * (p["sat_mean"] / sm), 0, 255)
    x = cv2.cvtColor(_clip8(hsv), cv2.COLOR_HSV2RGB).astype(np.float64)
    Y = _lum(x)
    return _clip8((x - Y.mean()) * (p["lum_std"] * 255 / (Y.std() + 1e-6)) + p["lum_mean"] * 255)


def op_colour_jitter(img, delta, rng):
    b, c, s = rng.uniform(1 - delta, 1 + delta, 3)
    x = img.astype(np.float64) * b
    my = _lum(x).mean()
    x = (x - my) * c + my
    g = _lum(x)[..., None]
    return _clip8(g + (x - g) * s)


def op_blur(img, sigma, rng=None):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def op_noise(img, sigma, rng):
    return _clip8(img.astype(np.float64) + rng.normal(0.0, sigma, img.shape))


def op_noise_floor(img, target, rng):
    add = math.sqrt(max(target ** 2 - immerkaer(grey(img)) ** 2, 0.0))
    n = rng.normal(0.0, 1.0, img.shape[:2])[..., None]    # achromatic (same in R, G, B): the GREY-level floor is met exactly;
    return img.copy() if add == 0 else _clip8(img.astype(np.float64) + add * n)   # always drawn: same rng use per image


def op_jpeg(img, q_lo, q_hi, rng):
    q = int(rng.integers(q_lo, q_hi + 1))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=q, subsampling=2)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def op_loader(img, rng):
    from ai_detection_module.data.loader import AugConfig, augment
    out, _, _ = augment(img, np.zeros(img.shape[:2], np.uint8), rng, AugConfig())
    return out


OPS = {"downscale": op_downscale, "colour_norm": op_colour_norm, "colour_jitter": op_colour_jitter, "blur": op_blur,
       "noise_floor": op_noise_floor, "noise": op_noise, "jpeg": op_jpeg, "loader": op_loader}


def run_op(o, img, rng):
    kw = {k: v for k, v in o.items() if k != "op"}
    return OPS[o["op"]](img, rng=rng, **kw)


def views(base, arm, seed, sample_id):
    """-> (fit_view, score_view, treated). No label argument: the policy cannot depend on the class."""
    rp = rng_of(arm["id"], seed, sample_id, "p")
    p_img = base
    for o in arm["p"]:
        p_img = run_op(o, p_img, rp)
    a_img, applied = p_img, False
    if arm["a"]:
        ra = rng_of(arm["id"], seed, sample_id, "a")
        for o in arm["a"]:
            coin = ra.random()
            if o["op"] == "loader" or coin < P_AUG:
                a_img = run_op(o, a_img, ra); applied = True
    return a_img, p_img, bool(arm["p"]) or applied


def matched_tile(rgb, sample_id):
    return probe.matched(rgb, rng_of("matched", sample_id, 0))


# ------------------------------------------------------------------------------------------------ features
def features10(img):
    return probe.features(img)


def _kurt(x):
    x = np.asarray(x, np.float64).ravel()
    v = x.var()
    return float(((x - x.mean()) ** 4).mean() / (v * v) - 3.0) if v > 1e-12 else 0.0


def _radial(g):
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - f.shape[0] // 2, xx - f.shape[1] // 2)
    return f, r / max(r.max(), 1e-9)


def featuresR(img):
    g = grey(img).astype(np.float32)
    out = []
    res = []
    for s in (1.0, 0.5, 0.25):
        gs = g if s == 1.0 else cv2.resize(g, (max(8, int(round(g.shape[1] * s))), max(8, int(round(g.shape[0] * s)))), interpolation=cv2.INTER_AREA)
        res.append(cv2.filter2D(gs, cv2.CV_32F, KV)[2:-2, 2:-2])
    out += [float(r.std()) for r in res] + [_kurt(r) for r in res]
    P, r = _radial(g.astype(np.float64))
    bins = np.linspace(0.02, 0.9, 65)
    idx = np.digitize(r.ravel(), bins)
    pv = P.ravel()
    xs, ys = [], []
    for b in range(1, 65):
        m = idx == b
        if m.any() and pv[m].mean() > 0:
            xs.append(np.log((bins[b - 1] + bins[b]) / 2)); ys.append(np.log(pv[m].mean()))
    out.append(float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 2 else 0.0)
    tot = pv.sum() + 1e-12
    for lo, hi in ((0, .125), (.125, .25), (.25, .5), (.5, 1.0001)):
        out.append(float(pv[(r.ravel() >= lo) & (r.ravel() < hi)].sum() / tot))
    out.append(immerkaer(g))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    out += [float(v) for v in np.percentile(np.hypot(gx, gy), [50, 90, 99])]
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    out.append(float(np.mean([cv2.Laplacian(ycc[..., k], cv2.CV_32F).std() for k in (1, 2)])))
    return out


def ela_map(img, q=90):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=q)
    re = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(np.float32)
    return np.abs(img.astype(np.float32) - re).mean(2)


def ssim(a, b):
    """Wang et al. (2004), Gaussian window sigma 1.5, on luminance; inputs uint8 RGB of equal size."""
    x, y = grey(a), grey(b)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    bl = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = bl(x), bl(y)
    sxx, syy, sxy = bl(x * x) - mx * mx, bl(y * y) - my * my, bl(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(m.mean())


def phash_dist(a, b):
    from ai_detection_module.data.fgen_checks import phash_dist as pd
    return pd(a, b)


def to_size(img, ref):
    return img if img.shape[:2] == ref.shape[:2] else cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_CUBIC)


def distortion(base, view):
    """Treated (fit) view vs untreated tile, at tile size."""
    v = to_size(view, base)
    mse = float(((base.astype(np.float64) - v) ** 2).mean())
    ea, eb = ela_map(base).ravel(), ela_map(v).ravel()
    ec = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 1e-9 and eb.std() > 1e-9 else 1.0
    return {"mse": mse, "ssim": ssim(base, v), "phash": phash_dist(base, v), "ela_corr": ec}


# ------------------------------------------------------------------------------------------------ statistics
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _auc_rank(y, s):
    """Mann-Whitney AUC with mid-ranks for ties (equals sklearn roc_auc_score); nan if one class is missing."""
    from scipy.stats import rankdata
    n1 = int(np.sum(y == 1)); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def oof_fit_score(Xf, Xs, y, groups, n_splits=5):
    """Out-of-fold scores: fit on the FIT view of the training folds, score the SCORE view of the held-out fold.
    With Xf is Xs this equals probe.oof_scores."""
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y); groups = np.asarray(groups)
    k = min(n_splits, len(np.unique(groups)))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(Xf, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        oof[te] = probe._model().fit(Xf[tr], y[tr]).predict_proba(Xs[te])[:, 1]
    return oof


def fit_score(Xf_train, y_train, Xs_test):
    return probe._model().fit(Xf_train, y_train).predict_proba(Xs_test)[:, 1]


class Boot:
    """Fixed group-bootstrap resamples (shared by every arm of a set -> paired comparisons)."""
    def __init__(self, groups, B=2000, seed=0):
        g = np.asarray(groups)
        self.ug = sorted(set(g.tolist()))
        idx = {u: np.flatnonzero(g == u) for u in self.ug}
        rng = np.random.default_rng(seed)
        self.takes = [np.concatenate([idx[self.ug[j]] for j in draw]) for draw in rng.integers(0, len(self.ug), (B, len(self.ug)))]

    def aucs(self, y, s):
        y = np.asarray(y); s = np.asarray(s, np.float64)
        return np.array([_auc_rank(y[t], s[t]) for t in self.takes])

    def ci(self, y, s):
        v = self.aucs(y, s); v = v[np.isfinite(v)]
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    def paired(self, y, s_arm, s_base):
        d = self.aucs(y, s_arm) - self.aucs(y, s_base)
        d = d[np.isfinite(d)]
        return {"delta_ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                "p_one_sided": float((1 + np.sum(d >= 0)) / (len(d) + 1))}


def holm(pvals: dict, alpha=0.05):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = {"p": p, "p_holm": run, "reject": run < alpha}
    return out


def single_feature(X, y, names):
    y = np.asarray(y)
    out = {}
    for j, n in enumerate(names):
        col = X[:, j]
        a = _auc(y, col) if len(np.unique(col)) > 1 else 0.5
        out[n] = {"auc": round(max(a, 1 - a), 4), "median_F": round(float(np.median(col[y == 1])), 5),
                  "median_A": round(float(np.median(col[y == 0])), 5)}
    return out


ABLATION_GROUPS = {"smoothness": ["hf_ratio", "lap_var_log"], "colour": ["sat_mean", "val_mean", "val_std"], "jpeg": ["jpeg_grid"]}


def probe_block(Xf, Xs, y, groups, gens, boot, boot_gen, names, base_scores=None, detail=True):
    """Pooled OOF AUC + CI (+ paired test vs base), per generator (own OOF + CI), transfer matrix, singles, ablations."""
    y = np.asarray(y); gens = np.asarray(gens)
    s = oof_fit_score(Xf, Xs, y, groups)
    r = {"auc": round(_auc(y, s), 4), "ci95": boot.ci(y, s), "n": int(len(y)), "n_groups": int(len(set(groups)))}
    if base_scores is not None:
        r["vs_B0"] = boot.paired(y, s, base_scores)
    per = {}
    for g in sorted(set(gens.tolist())):
        m = gens == g
        sg = oof_fit_score(Xf[m], Xs[m], y[m], np.asarray(groups)[m])
        per[g] = {"auc": round(_auc(y[m], sg), 4), "ci95": boot_gen[g].ci(y[m], sg), "n": int(m.sum())}
    r["per_generator"] = per
    if detail:
        T = {}
        for a in per:
            ma = gens == a
            T[a] = {}
            for b in per:
                mb = gens == b
                T[a][b] = per[a]["auc"] if a == b else round(_auc(y[mb], fit_score(Xf[ma], y[ma], Xs[mb])), 4)
        r["transfer"] = T
        r["single_feature"] = single_feature(Xs, y, names)
        if names == probe.FEATURES:
            abl = {}
            for j, n in enumerate(names):
                keep = [i for i in range(len(names)) if i != j]
                abl[f"without_{n}"] = round(_auc(y, oof_fit_score(Xf[:, keep], Xs[:, keep], y, groups)), 4)
            for gname, cols in ABLATION_GROUPS.items():
                keep = [i for i, n in enumerate(names) if n not in cols]
                abl[f"without_group_{gname}"] = round(_auc(y, oof_fit_score(Xf[:, keep], Xs[:, keep], y, groups)), 4)
            r["ablation_auc"] = abl
    return r, s


# ------------------------------------------------------------------------------------------------ data
def load_set(rows_F, A_by_id, raw, name):
    """rows_F: F rows of one partition (manifest order). Returns list of image records (A first? no: F, A interleaved
    by pair) with untreated matched tiles. Labels y: F=1, A=0. Group = source photo."""
    recs = []
    for r in rows_F:
        a = A_by_id[r["paired_with"]]
        for row, y in ((a, 0), (r, 1)):
            with Image.open(os.path.join(raw, row["image_path"])) as im:
                rgb = np.asarray(im.convert("RGB"))
            recs.append({"sample_id": row["sample_id"], "y": y, "group": r["group_id"], "generator": r["generator"],
                         "split": r["split"], "prompt": r["prompt"], "tile": matched_tile(rgb, row["sample_id"])})
    for x in recs:
        assert x["generator"] in TRAIN_GENS + [HELDOUT]
    return {"name": name, "recs": recs, "y": np.array([x["y"] for x in recs]), "groups": [x["group"] for x in recs],
            "gens": np.array([x["generator"] for x in recs])}


def partitions(manifest_rows):
    F = [r for r in manifest_rows if r["image_class"] == "F"]
    A = {r["sample_id"]: r for r in manifest_rows if r["image_class"] == "A"}
    S = [r for r in F if r["generator"] in TRAIN_GENS and r["split"] == "training"]
    C = [r for r in F if r["generator"] in TRAIN_GENS and r["split"] == "validation"]
    X = [r for r in F if r["generator"] == HELDOUT]
    return S, C, X, A


def guard_selection(dset):
    bad = [x["sample_id"] for x in dset["recs"] if x["split"] != "training" or x["generator"] not in TRAIN_GENS]
    assert not bad, f"selection must use ONLY training-split pairs of the training generators: {bad[:3]}"
    return True


# ------------------------------------------------------------------------------------------------ reproduction (stage 0)
def reproduce_h3(manifest_rows, raw):
    """The exact CPU-notebook H3 computation (sequential matched RNG, seed 0, row order pool_A + pool_F)."""
    Fr = [r for r in manifest_rows if r["image_class"] == "F"]
    Ar = {r["sample_id"]: r for r in manifest_rows if r["image_class"] == "A"}
    out = {}

    def contrast(neg, pos, gate=None):
        rows = neg + pos
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        g = [r["group_id"] for r in rows]
        return probe.probe_report(probe.feature_table(rows, raw, "matched", seed=0), y, g, gate=gate, seed=0)

    pool_F = [r for r in Fr if r["generator"] in TRAIN_GENS]
    out["pooled"] = contrast([Ar[r["paired_with"]] for r in pool_F], pool_F, gate=GATE)
    out["per_generator"] = {g: contrast([Ar[r["paired_with"]] for r in Fr if r["generator"] == g], [r for r in Fr if r["generator"] == g],
                                        gate=GATE)["probe_auc"] for g in TRAIN_GENS}
    return out


def check_reproduction(rep, target, tol=0.005):
    p = rep["pooled"]
    d = {"pooled_auc": abs(p["probe_auc"] - target["pooled_auc"]),
         **{f"single_{k}": abs(p["single_feature_auc"][k] - v) for k, v in target["single_feature_auc"].items()},
         **{f"gen_{k}": abs(rep["per_generator"][k] - v) for k, v in target["per_generator"].items()}}
    return {"max_abs_diff": round(max(d.values()), 4), "diffs": {k: round(v, 4) for k, v in d.items()},
            "ok": all(v <= tol for v in d.values()), "tolerance": tol,
            "note": "reproducibility check only; not a treatment-selection result"}


# ------------------------------------------------------------------------------------------------ LEP (local-edit evidence)
def lep_select(pair_rows, frozen_groups, per_variant=40):
    cfg = CONFIG["lep"]
    P = [r for r in pair_rows if r.get("image_class") == "P" and r.get("split") == "training"
         and r.get("variant") in cfg["variants_ai"] + cfg["variants_non_ai"] and r.get("group_id") not in frozen_groups
         and r.get("mask_path")]
    out = []
    for v in cfg["variants_ai"] + cfg["variants_non_ai"]:
        best = {}
        for r in sorted([r for r in P if r["variant"] == v], key=lambda r: hashlib.sha256(("r3d8|lep|" + r["sample_id"]).encode()).hexdigest()):
            best.setdefault(r["group_id"], r)
        out += list(best.values())[:per_variant]
    return out


def lep_prepare(rgb, mask, sample_id):
    n = 512
    interp = cv2.INTER_AREA if min(rgb.shape[:2]) > n else cv2.INTER_CUBIC
    img = cv2.resize(rgb, (n, n), interpolation=interp)
    m = cv2.resize((mask > 127).astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    q = int(rng_of("lep_jpeg", sample_id).integers(70, 96))
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")), m


def _hf(gp):
    f = np.abs(np.fft.fftshift(np.fft.fft2(gp - gp.mean())))
    yy, xx = np.indices(f.shape); r = np.hypot(yy - f.shape[0] // 2, xx - f.shape[1] // 2); r /= max(r.max(), 1e-9)
    return float(f[r > 0.5].sum() / (f.sum() + 1e-9))


def _patches(a, ps):
    """(H, W) -> (256, ps, ps) for the 16 x 16 grid (top-left aligned, remainder dropped)."""
    a = a[:16 * ps, :16 * ps]
    return a.reshape(16, ps, 16, ps).transpose(0, 2, 1, 3).reshape(256, ps, ps)


_HFMASK = {}


def lep_patches(view, mask):
    """Per-patch features on a 16 x 16 grid; filters run on the whole image (no patch-border artefacts).
    noise_sigma = Immerkaer formula over the patch; lap_var_log = log1p(var(Laplacian)); hf_ratio = FFT amplitude share
    above half the normalised radius; res_kurt = excess kurtosis of the KV residual; ela_mean = mean ELA (q90)."""
    n = view.shape[0]
    m = cv2.resize(mask, (view.shape[1], n), interpolation=cv2.INTER_NEAREST).astype(np.float64)
    ps = n // 16
    g = grey(view)
    c = np.abs(cv2.filter2D(g, cv2.CV_64F, _IMM, borderType=cv2.BORDER_REFLECT))
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).astype(np.float64)
    res = cv2.filter2D(g.astype(np.float32), cv2.CV_32F, KV).astype(np.float64)
    e = ela_map(view).astype(np.float64)
    G, C, L, R, E, Mk = (_patches(z, ps) for z in (g, c, lap, res, e, m))
    sig = C.sum((1, 2)) * math.sqrt(math.pi / 2) / (6.0 * ps * ps)
    lv = np.log1p(L.var((1, 2)))
    if ps not in _HFMASK:
        yy, xx = np.indices((ps, ps)); r = np.hypot(yy - ps // 2, xx - ps // 2); _HFMASK[ps] = r / max(r.max(), 1e-9) > 0.5
    A = np.abs(np.fft.fftshift(np.fft.fft2(G - G.mean((1, 2), keepdims=True)), axes=(1, 2)))
    hf = A[:, _HFMASK[ps]].sum(1) / (A.sum((1, 2)) + 1e-9)
    Rc = R - R.mean((1, 2), keepdims=True); v = (Rc ** 2).mean((1, 2))
    ku = np.where(v > 1e-12, (Rc ** 4).mean((1, 2)) / np.maximum(v, 1e-12) ** 2 - 3.0, 0.0)
    F = np.stack([sig, lv, hf, ku, E.mean((1, 2))], 1)
    return F, F - np.median(F, 0), Mk.mean((1, 2))


def lep_eval(items, arm, seed, B=2000):
    """items: [{'sample_id', 'variant', 'ai', 'mask_area', 'img', 'mask'}] (prepared). Inference view = P ops only."""
    if not arm["p"] and arm["id"] != "B0":            # B0 IS computed: it is the reference for A8
        return {"applicable": False, "note": "no P ops: the inference view is untouched, local evidence unchanged (= B0)"}
    rows = {True: [], False: []}
    incons = {True: [], False: []}
    for it in items:
        rp = rng_of(arm["id"], seed, it["sample_id"], "p")
        v = it["img"]
        for o in arm["p"]:
            v = run_op(o, v, rp)
        raw_F, Fc, frac = lep_patches(v, it["mask"])
        keep = (frac >= 0.5) | (frac == 0)
        lab = (frac >= 0.5).astype(int)
        for f, l in zip(Fc[keep], lab[keep]):
            rows[it["ai"]].append((it["sample_id"], it["mask_area"], l, f))
        if (lab[keep] == 1).any() and (lab[keep] == 0).any():
            se, sc = np.median(raw_F[frac >= 0.5, 0]), np.median(raw_F[frac == 0, 0])
            incons[it["ai"]].append(abs(se - sc) / (sc + 1e-6))
    out = {"applicable": True}
    for ai, key in ((True, "ai"), (False, "non_ai")):
        R = rows[ai]
        if not R or len({r[2] for r in R}) < 2:
            out[key] = None; continue
        ids = [r[0] for r in R]; y = np.array([r[2] for r in R]); X = np.array([r[3] for r in R]); area = np.array([r[1] for r in R])
        s = oof_fit_score(X, X, y, ids)
        bt = Boot(ids, B=B, seed=0)
        small = area < 0.10
        out[key] = {"auc": round(_auc(y, s), 4), "ci95": bt.ci(y, s), "n_images": len(set(ids)), "n_patches": int(len(y)),
                    "small_auc": round(_auc(y[small], s[small]), 4) if small.any() and len(np.unique(y[small])) == 2 else None,
                    "n_small_images": len({i for i, sm in zip(ids, small) if sm}),
                    "noise_inconsistency_median": round(float(np.median(incons[ai])), 4) if incons[ai] else None}
    return out


# ------------------------------------------------------------------------------------------------ one arm on one set
def eval_arm(dset, arm, seed, clip=None, text_emb=None, base=None, lep_items=None, detail=True, B=2000):
    """Returns (metrics dict, arrays dict). base: the B0 arrays of this set (for paired tests and semantic deltas).
    Probe-R features are computed here but returned ONLY in arrays['sealed_R_*'] (never in metrics)."""
    recs = dset["recs"]
    fit_v, score_v, treated = [], [], []
    for x in recs:
        f, s, t = views(x["tile"], arm, seed, x["sample_id"])
        fit_v.append(f); score_v.append(s); treated.append(t)
    same = all(f is s for f, s in zip(fit_v, score_v))
    X10f = np.array([features10(v) for v in fit_v]); X10s = X10f if same else np.array([features10(v) for v in score_v])
    XRf = np.array([featuresR(v) for v in fit_v]); XRs = XRf if same else np.array([featuresR(v) for v in score_v])
    y, groups, gens = dset["y"], dset["groups"], dset["gens"]
    if "_boot" not in dset:
        dset["_boot"] = Boot(groups, B=B, seed=0)
        dset["_boot_gen"] = {g: Boot([gr for gr, gg in zip(groups, gens) if gg == g], B=B, seed=0) for g in sorted(set(gens.tolist()))}
    p10, s10 = probe_block(X10f, X10s, y, groups, gens, dset["_boot"], dset["_boot_gen"], probe.FEATURES,
                           base_scores=None if base is None else base["oof10"], detail=detail)
    m = {"arm": arm["id"], "seed": seed, "set": dset["name"], "kind": arm["kind"], "probe10": p10}
    arrays = {"X10_fit": X10f, "X10_score": X10s, "oof10": s10, "sealed_R_fit": XRf, "sealed_R_score": XRs}
    if clip is not None:
        Ef = clip.images(fit_v); Es = Ef if same else clip.images(score_v)
        sC = oof_fit_score(Ef, Es, y, groups)
        m["probeC"] = {"auc": round(_auc(y, sC), 4), "ci95": dset["_boot"].ci(y, sC)}
        arrays.update(clip_fit=Ef, clip_score=Es, oofC=sC)
    tr = np.array(treated)
    if base is not None and tr.any():
        d = [distortion(x["tile"], v) for x, v, t in zip(recs, fit_v, tr) if t]
        mse = float(np.mean([z["mse"] for z in d]))
        sem = {"n_treated": int(tr.sum()), "psnr_db": round(10 * math.log10(255 ** 2 / mse), 3) if mse > 0 else 99.0,
               "ssim_median": round(float(np.median([z["ssim"] for z in d])), 4),
               "phash_median": float(np.median([z["phash"] for z in d])),
               "phash_le4_share": round(float(np.mean([z["phash"] <= 4 for z in d])), 4),
               "phash_le10_share": round(float(np.mean([z["phash"] <= 10 for z in d])), 4),
               "ela_corr_median": round(float(np.median([z["ela_corr"] for z in d])), 4)}
        if clip is not None:
            cos = np.sum(arrays["clip_fit"][tr] * base["clip_score"][tr], 1)
            cap_t = np.sum(arrays["clip_fit"][tr] * text_emb[tr], 1); cap_b = np.sum(base["clip_score"][tr] * text_emb[tr], 1)
            sem.update(clip_cos_median=round(float(np.median(cos)), 4), caption_delta_mean=round(float(np.mean(cap_t - cap_b)), 5))
        m["semantic"] = sem
    if lep_items is not None:
        m["lep"] = lep_eval(lep_items, arm, seed, B=B)
    return m, arrays


# ------------------------------------------------------------------------------------------------ selection, lock, veto
def criteria(results, b0, alpha=0.05):
    """results: {arm_id: {seed: metrics}} on S (B0 excluded). b0: B0 metrics on S. Uses NO probe-R information."""
    pv = {a: max(r[s]["probe10"]["vs_B0"]["p_one_sided"] for s in r) for a, r in results.items()}
    H = holm(pv, alpha)
    lep0 = b0.get("lep") or {}
    out = {}
    for a, r in results.items():
        seeds = sorted(r)
        c = {}
        c["A1"] = all(r[s]["probe10"]["auc"] <= GATE for s in seeds)
        c["A2"] = bool(H[a]["reject"])
        c["A4"] = all(r[s]["semantic"]["clip_cos_median"] >= 0.95 and r[s]["semantic"]["caption_delta_mean"] >= -0.01 for s in seeds)
        c["A5"] = all(r[s]["probeC"]["auc"] >= b0["probeC"]["auc"] - 0.05 for s in seeds)
        c["A6"] = ARM[a]["kind"] in ("P", "A", "P+A")
        c["A7"] = all(all(v["ci95"][0] <= GATE for v in r[s]["probe10"]["per_generator"].values()) for s in seeds)

        def lep_ok(s):
            L = r[s].get("lep") or {}
            if not L.get("applicable"):
                return True
            a0, a1 = (lep0.get("ai") or {}), (L.get("ai") or {})
            if not a0 or not a1:
                return False
            ok = a1["auc"] >= a0["auc"] - 0.05
            if a0.get("small_auc") is not None:
                ok = ok and a1.get("small_auc") is not None and a1["small_auc"] >= a0["small_auc"] - 0.05
            return ok
        c["A8"] = all(lep_ok(s) for s in seeds)
        out[a] = {"criteria": c, "candidate": all(c.values()), "p_max_over_seeds": pv[a], "p_holm": H[a]["p_holm"],
                  "psnr_mean": round(float(np.mean([r[s]["semantic"]["psnr_db"] for s in seeds])), 3),
                  "auc_by_seed": {s: r[s]["probe10"]["auc"] for s in seeds}, "n_ops": ARM[a]["n_ops"]}
    return out


def choose(crit):
    cands = [a for a, v in crit.items() if v["candidate"]]
    if not cands:
        return None
    order = [a["id"] for a in ARMS]
    best = max(crit[a]["psnr_mean"] for a in cands)
    top = [a for a in cands if best - crit[a]["psnr_mean"] < 0.01]
    return sorted(top, key=lambda a: (crit[a]["n_ops"], order.index(a)))[0]


def _canon(obj):
    return json.dumps({k: v for k, v in obj.items() if k != "locked_utc"}, sort_keys=True, default=str)


def write_lock(path, obj):
    """Write selection_frozen.json once. Rewriting identical content is a no-op; different content is refused."""
    if os.path.exists(path):
        old = json.load(open(path))
        if _canon(old) != _canon(json.loads(json.dumps(obj, default=str))):
            raise RuntimeError(f"{path} exists with DIFFERENT content: the selection is locked and cannot be changed")
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def require_lock(path, sha_path):
    assert os.path.exists(path) and os.path.exists(sha_path), "selection is not locked yet: run the selection stage first"
    want = open(sha_path).read().split()[0]
    have = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert want == have, "selection_frozen.json changed after locking"
    return json.load(open(path))


def probeR_pooled(arrs_S, dset):
    s = oof_fit_score(arrs_S["sealed_R_fit"], arrs_S["sealed_R_score"], dset["y"], dset["groups"])
    return {"auc": round(_auc(dset["y"], s), 4), "ci95": dset["_boot"].ci(dset["y"], s)}


def confirmation_status(prim_by_seed, probeR_by_seed):
    if all(p["auc"] <= GATE for p in prim_by_seed.values()) and all(r["auc"] <= GATE for r in probeR_by_seed.values()):
        return "CONFIRMED"
    if any(p["ci95"][0] > GATE for p in prim_by_seed.values()):
        return "NOT CONFIRMED"
    return "INCONCLUSIVE"


def transfer_auc(Xf_train, y_train, Xs_test, y_test, boot=None):
    s = fit_score(Xf_train, y_train, Xs_test)
    r = {"auc": round(_auc(y_test, s), 4)}
    if boot is not None:
        r["ci95"] = boot.ci(y_test, s)
    return r


def versions():
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version()}
    for p in ("numpy", "opencv-python", "opencv-python-headless", "opencv-contrib-python", "pillow", "scikit-learn", "scipy",
              "torch", "transformers", "onnxruntime"):
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    try:
        from PIL import features as pf
        out["libjpeg_turbo"] = pf.version("libjpeg_turbo")
    except Exception:
        pass
    out["cv2_build"] = cv2.__version__
    return out
