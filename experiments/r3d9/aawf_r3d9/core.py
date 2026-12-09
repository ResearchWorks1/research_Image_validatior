"""R3-D9 core: frozen configuration, data, encoding conditions, views, features, grouped nested CV, threshold
calibration, metrics, hypotheses, criteria and verdict. EXPLORATORY PILOT; nothing here changes the F2 gate.

Image types per photo (group = COCO photo; all types of a photo always share split, fold and view draws):
  A    authentic: original COCO JPEG (decoded)
  A1   authentic re-encoded once more with E1 (A's own JPEG tables)       -> matched JPEG history with V
  V    VAE reconstruction, stored E1 JPEG (decoded original -> VAE -> E1)  [PROXY class, not fully-AI ground truth]
  Vp   VAE reconstruction, stored lossless PNG                             -> matched JPEG history with A
  F    fully AI-generated F2 image, stored E1 JPEG
Encoding conditions for A-vs-V: H0 = A vs V (as stored), H1 = A1 vs V (PRIMARY, both: original JPEG + E1),
H2 = A vs Vp (both: original JPEG only). Features are computed from decoded pixel arrays only; the file container
never reaches a feature, and every image then passes the same class-independent view (incl. one JPEG step).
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

from ai_detection_module.data import probe, fgen
from aawf_r3d8 import mitigation as M8

VERSION = "r3d9_v1"
TRAIN_GENS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"]
HELDOUT = "flux1_schnell"
DECODER = {"sdxl_base_1_0": "vae_sdxl", "pixart_sigma_512": "vae_pixart", "sd35_medium": "vae_sd35", "flux1_schnell": "vae_flux"}
ARCH = {"vae_sdxl": "4ch", "vae_pixart": "4ch", "vae_sd35": "16ch", "vae_flux": "16ch"}
SEEDS = [0, 1, 2]
VIEWS = ["Vg", "Vn"]
C_GRID = [0.01, 0.1, 1.0, 10.0]
BACKBONES = ["clip", "dino"]
CONTRASTS = ["TF", "TV", "TFV", "TFVm"]
GATE_REF = 0.65
B = 2000
CLIP_MODEL = ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
DINO_MODEL = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")

CONFIG = {
    "experiment": "R3-D9 aligned-pair pilot", "version": VERSION,
    "status": "EXPLORATORY PILOT: no verdict changes CP2, Phase 3, F2 or the 0.65 F2 gate",
    "approved_by_user": "2026-11-25 (design v1 + corrections)",
    "safeguards": ["a low shortcut-probe AUC does not prove the data are unbiased",
                   "VAE reconstruction (V) is a PROXY class, not fully AI-generated ground truth",
                   "the aligned-pair probe result does not replace the F2 gate",
                   "high CLIP/DINOv2 AUC does not prove robust generalisation",
                   "a PARTIAL verdict failing C3 is not evidence that aligned training can replace F2 training",
                   "R3-D9 evaluates GLOBAL AI detection only: not localisation, not complete reference-aware detection, not ownership"],
    "labels": {"A": "authentic", "A1": "authentic, re-encoded E1 (control)", "V": "ai_reconstructed PROXY (E1)",
               "Vp": "ai_reconstructed PROXY (lossless PNG)", "F": "fully_ai", "P_sp": "ai_spliced (TGIF SD2, exploratory)",
               "P_fr": "ai_regenerated (TGIF SD2, exploratory)"},
    "encoding_conditions": {"H0": "A vs V (as stored: 1 vs 2 JPEG steps)", "H1": "A1 vs V (PRIMARY: 2 vs 2, same tables)",
                            "H2": "A vs Vp (1 vs 1)", "note": "features from decoded pixels only; the same view JPEG step for all"},
    "partitions": {"S": "training split, training generators: 119 photos (46/39/34)", "C": "validation: 28 photos (10/9/9), opened once after the freeze",
                   "T": "testing_candidate: untouched", "X": "FLUX 55 photos, exploratory after the freeze",
                   "E": "TGIF SD2 sd2-sp/sd2-fr training split, <= 40 photos each, exploratory, separate stage",
                   "excluded": ["VAE rows without eligible F: pixart 373255, sd35 427467, flux 433019",
                                "TGIF sdxl-fr and ps-sp (reserved unseen tests)"]},
    "decoders": {"map": DECODER, "architecture": ARCH,
                 "equivalence": "resources/vae_equivalence.json: SDXL vs PixArt = DIFFERENT weights (0/248 tensors equal); "
                                "SD3.5 vs FLUX not tensor-compared (gated), file hashes differ",
                 "families_for_LODO": {"decoder": ["vae_sdxl", "vae_pixart", "vae_sd35"], "architecture": ["4ch", "16ch"]}},
    "views": {"Vg": "probe.matched (square short-side crop -> 512 -> JPEG q U[70,95]); draws from rng(seed_of('r3d9view', group, seed)) "
                    "fresh per image => identical crop/quality for every image of a photo",
              "Vn": "native 224x224 crop (no resampling) -> JPEG q U[70,95]; rng(seed_of('r3d9native', group, seed))",
              "seeds": SEEDS},
    "perturbations_before_view": {"blur0.8": "GaussianBlur sigma 0.8", "down0.5": "INTER_AREA x0.5 then INTER_CUBIC back to size",
                                  "down0.75": "INTER_AREA x0.75 then INTER_CUBIC back", "jpeg60": "PIL JPEG q60 4:2:0",
                                  "noise2": "Gaussian sigma 2 per pixel/channel, rng(seed_of('r3d9noise', sample, seed))",
                                  "reserved_not_used": ["blur >= 1.0", "webp", "social_chain"]},
    "features": {"P10": "probe.FEATURES", "PR": "aawf_r3d8 probe-R (16)",
                 "clip": {"repo": CLIP_MODEL[0], "revision": CLIP_MODEL[1], "vector": "L2-normalised image embedding (processor defaults)"},
                 "dino": {"repo": DINO_MODEL[0], "revision": DINO_MODEL[1],
                          "vector": "concat(CLS, mean patch) of last_hidden_state, L2-normalised; Vg: processor defaults "
                                    "(resize 256, crop 224); Vn: do_resize=False, do_center_crop=False (224 input as is)"}},
    "contrasts": {"TF": "A vs F (F2 baseline)", "TV": "A1 vs V (aligned, primary encoding H1)", "TV_H0": "A vs V (diagnostic only)",
                  "TFV": "A, A1 vs F, V (full data, class_weight balanced)",
                  "TFVm": "sample-count matched: per photo either (A1, V) or (A, F) by sha256(group) parity -> 119 + 119"},
    "classifier": {"model": "Pipeline(StandardScaler, LogisticRegression(C, class_weight='balanced', max_iter=5000))",
                   "C_grid": C_GRID, "views": VIEWS,
                   "nested_cv": "outer GroupKFold(5) over S photos; inner GroupKFold(4) on the outer-training photos selects (view, C) by "
                                "mean inner OOF ROC-AUC on the contrast's own task; ties -> smaller C, then Vg; scaler fitted inside each fit",
                   "final": "(view, C) by GroupKFold(5) OOF AUC on all S; refit on all S; one frozen model per (contrast, backbone, seed)",
                   "primary_TV_backbone": "higher mean (over seeds) nested-OOF AUC of TV (A1 vs V) on S"},
    "threshold": {"tau": "95th percentile (numpy linear) of NESTED OUT-OF-FOLD S scores of ORIGINAL authentic images A, per frozen "
                         "(contrast, backbone, seed): the predefined 5 % FPR operating point; never in-sample; locked in freeze.json "
                         "before any validation data are loaded",
                  "note": "28 validation photos cannot establish a population FPR of 5 % (FPR resolution 1/28 = 3.6 %)"},
    "evaluation": {"E-AV": "H1 (A1 vs V) primary; H0, H2 reported", "E-AF": "A vs F primary; A1 vs F reported",
                   "LODO": "S only: TV with the frozen primary (view, C) trained on two decoders' photos, tested on the third (and by architecture)",
                   "JPEG-H": "S nested OOF of TV under H0 and H2; TV_H0 diagnostic trained on H0, tested on H1/H2",
                   "ST-A": "C: authentic A with blur0.8 / down0.5 -> FPR at tau", "ST-F": "C: F with noise2 -> TPR at tau",
                   "ROB": "C: class-independent blur0.8, jpeg60, down0.75 -> AUC change",
                   "FEAT": "Spearman rho(score, hf_ratio / lap_var_log / sat_mean / val_mean) within class (S OOF, C)",
                   "X": "FLUX exploratory", "E": "TGIF SD2 exploratory, by mask-area bin (<0.10, 0.10-0.30, >0.30)"},
    "metrics": ["ROC-AUC", "PR-AUC (average precision; AI positive)", "balanced accuracy at tau", "TPR, FPR at tau with Wilson 95 % CI",
                "confusion counts TP FN FP TN"],
    "statistics": {"bootstrap": {"B": B, "seed": 0, "unit": "photo (all images of a photo together)", "ci": "95 % percentile",
                                 "paired": "same resamples for every model on a set"},
                   "hypotheses": {"H2": "primary TV, C, E-AV (H1): AUC > 0.5", "H3": "primary TV, C, E-AF: AUC > 0.5",
                                  "H4": "primary TV's ST-A (blur0.8) FPR increase < TF's (same backbone), C"},
                   "p_values": "one-sided bootstrap: H2/H3 p = (1 + #{AUC_b <= 0.5}) / (B + 1); H4 p = (1 + #{d_b >= 0}) / (B + 1), "
                               "d = increase_TV - increase_TF; seeds: p = max over seeds (intersection-union)",
                   "holm": "Holm-Bonferroni over {H2, H3, H4}, alpha 0.05"},
    "criteria": {"C1": "S, view Vg, H1: probe-10 and probe-R OOF AUC <= 0.65 (reference only), every seed",
                 "C2": "primary TV, C, E-AV (H1): AUC >= 0.75 and 95 % CI lower > 0.55, every seed",
                 "C3": "primary TV, C, E-AF: AUC >= 0.75, CI lower > 0.60, TPR@tau >= 0.40, observed FPR@tau <= 0.10, every seed",
                 "C4": "primary TV, C: ST-A blur0.8 FPR increase <= 0.10 AND <= TF's increase (same backbone), every seed",
                 "C5": "LODO (S): E-AV (H1) AUC >= 0.70 for each held-out decoder (sdxl, pixart, sd35), every seed",
                 "C6": "S: TV nested-OOF AUC under H0 and under H2 >= H1 AUC - 0.10, every seed",
                 "status": "provisional exploratory pilot criteria (approved 2026-11-25)"},
    "verdict": {"SUPPORTED": "C1-C6 all pass", "PARTIAL": "C1 and C2 pass, one or more of C3-C6 fail (all named)",
                "NOT_SUPPORTED": "C1 or C2 fails", "note": "no verdict approves CP2; PARTIAL failing C3 is not evidence that aligned training "
                                                         "can replace F2 training"},
    "stage0": {"h3_pooled": 0.8345, "vae_control_matched": {"sdxl_base_1_0": 0.5736, "pixart_sigma_512": 0.5777, "sd35_medium": 0.477},
               "tolerance": 0.005},
}


def config_json():
    return json.dumps(CONFIG, indent=1, sort_keys=True, default=str)


def config_sha256():
    return hashlib.sha256(config_json().encode()).hexdigest()


seed_of, rng_of = M8.seed_of, M8.rng_of


# ------------------------------------------------------------------------------------------------ data
def photos_from_manifests(man_rows, vae_rows):
    """-> list of photo dicts with A, V, F rows; eligible = complete triplet. Order: manifest order of F rows."""
    A = {r["sample_id"]: r for r in man_rows if r["image_class"] == "A"}
    Vg = {v["group_id"]: v for v in vae_rows}
    out = []
    for f in [r for r in man_rows if r["image_class"] == "F"]:
        v = Vg.get(f["group_id"])
        if v is None or v["vae_of"] != f["generator"]:
            continue
        a = A[f["paired_with"]]
        out.append({"group": f["group_id"], "gen": f["generator"], "decoder": DECODER[f["generator"]], "split": f["split"],
                    "prompt": f["prompt"], "A": a["image_path"], "F": f["image_path"], "V": v["image_path"],
                    "Vp": v["image_path"].replace("__e1.jpg", ".png"), "sid": {"A": a["sample_id"], "F": f["sample_id"], "V": v["sample_id"]}})
    return out


def partition(photos):
    S = [p for p in photos if p["gen"] in TRAIN_GENS and p["split"] == "training"]
    C = [p for p in photos if p["gen"] in TRAIN_GENS and p["split"] == "validation"]
    X = [p for p in photos if p["gen"] == HELDOUT]
    return S, C, X


def guard(photos, split, gens):
    bad = [p["group"] for p in photos if p["split"] != split or p["gen"] not in gens]
    assert not bad, f"partition guard: rows outside {split}/{gens}: {bad[:3]}"
    return True


def load(raw, rel):
    with Image.open(os.path.join(raw, rel)) as im:
        return np.asarray(im.convert("RGB"))


def reencode_e1(rgb, src_jpeg_path):
    spec, why = fgen.source_jpeg_spec(src_jpeg_path)
    assert spec is not None, why
    return np.asarray(Image.open(io.BytesIO(fgen.encode_e1(rgb, spec))).convert("RGB"))


def images_of(p, raw, types=("A", "A1", "V", "Vp", "F")):
    out = {}
    a = load(raw, p["A"])
    for t in types:
        if t == "A":
            out[t] = a
        elif t == "A1":
            out[t] = reencode_e1(a, os.path.join(raw, p["A"]))
        else:
            out[t] = load(raw, p[t])
    return out


# ------------------------------------------------------------------------------------------------ perturbations, views
def perturb(img, kind, sample_key, seed):
    if kind is None:
        return img
    if kind == "blur0.8":
        return cv2.GaussianBlur(img, (0, 0), 0.8)
    if kind.startswith("down"):
        k = float(kind[4:]); h, w = img.shape[:2]
        s = cv2.resize(img, (max(16, round(w * k)), max(16, round(h * k))), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "jpeg60":
        buf = io.BytesIO(); Image.fromarray(img).save(buf, "JPEG", quality=60, subsampling=2)
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    if kind == "noise2":
        r = rng_of("r3d9noise", sample_key, seed)
        return np.clip(np.rint(img.astype(np.float64) + r.normal(0, 2.0, img.shape)), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def view(img, v, group, seed):
    """Class-independent; the draws depend only on (group, seed), so all images of a photo get the same crop and quality."""
    if v == "Vg":
        return probe.matched(img, rng_of("r3d9view", group, seed))
    r = rng_of("r3d9native", group, seed)
    h, w = img.shape[:2]
    y, x, q = int(r.integers(0, h - 224 + 1)), int(r.integers(0, w - 224 + 1)), int(r.integers(70, 96))
    buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(img[y:y + 224, x:x + 224])).save(buf, "JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


# ------------------------------------------------------------------------------------------------ feature models
class Dino:
    def __init__(self, repo=DINO_MODEL[0], revision=DINO_MODEL[1], cache_dir=None, model=None, processor=None):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.model = model or AutoModel.from_pretrained(repo, revision=revision, cache_dir=cache_dir).eval()
        self.proc = processor or AutoImageProcessor.from_pretrained(repo, revision=revision, cache_dir=cache_dir)

    def images(self, rgbs, native=False, bs=32):
        out = []
        kw = {"do_resize": False, "do_center_crop": False} if native else {}
        with self.torch.no_grad():
            for i in range(0, len(rgbs), bs):
                x = self.proc(images=[Image.fromarray(r) for r in rgbs[i:i + bs]], return_tensors="pt", **kw)
                h = self.model(**x).last_hidden_state
                v = self.torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
                out.append((v / v.norm(dim=-1, keepdim=True)).numpy())
        return np.concatenate(out) if out else np.zeros((0, 768))


def embed(models, rgbs, v):
    """-> dict backbone -> array. models: {'clip': Clip, 'dino': Dino}."""
    out = {}
    if "clip" in models:
        out["clip"] = models["clip"].images(rgbs)
    if "dino" in models:
        out["dino"] = models["dino"].images(rgbs, native=(v == "Vn"))
    return out


def probe_feats(rgbs):
    return {"P10": np.array([probe.features(r) for r in rgbs]), "PR": np.array([M8.featuresR(r) for r in rgbs])}


# ------------------------------------------------------------------------------------------------ training sets
def tfvm_pick(group):
    """Sample-count-matched hybrid: per photo, (A1, V) if sha256 parity is even, else (A, F). Label-free, fixed."""
    return "AV" if int(hashlib.sha256(("r3d9|tfvm|" + group).encode()).hexdigest(), 16) % 2 == 0 else "AF"


def training_set(contrast, F, idx, groups):
    """F: dict type -> (n_photos, d) features for one (view, seed, backbone). idx: photo indices. -> X, y, g."""
    parts = {"TF": [("A", 0), ("F", 1)], "TV": [("A1", 0), ("V", 1)], "TV_H0": [("A", 0), ("V", 1)],
             "TFV": [("A", 0), ("A1", 0), ("F", 1), ("V", 1)]}
    if contrast == "TFVm":
        X, y, g = [], [], []
        for i in idx:
            pair = [("A1", 0), ("V", 1)] if tfvm_pick(groups[i]) == "AV" else [("A", 0), ("F", 1)]
            for t, lab in pair:
                X.append(F[t][i]); y.append(lab); g.append(groups[i])
        return np.array(X), np.array(y), np.array(g)
    X = np.concatenate([F[t][idx] for t, _ in parts[contrast]])
    y = np.concatenate([np.full(len(idx), lab) for _, lab in parts[contrast]])
    g = np.concatenate([np.asarray(groups)[idx] for _ in parts[contrast]])
    return X, y, g


OWN_TASK = {"TF": ("A", "F"), "TV": ("A1", "V"), "TV_H0": ("A", "V"), "TFV": None, "TFVm": None}


def own_task_auc(contrast, scores, idx):
    """AUC of a contrast on its own task for photos idx; scores: type -> array over all photos."""
    if OWN_TASK.get(contrast):
        n, p = OWN_TASK[contrast]
        return auc_pairs(scores[n][idx], scores[p][idx])
    return float(np.mean([auc_pairs(scores["A"][idx], scores["F"][idx]), auc_pairs(scores["A1"][idx], scores["V"][idx])]))


# ------------------------------------------------------------------------------------------------ models and CV
def make_model(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def _folds(n, k):
    from sklearn.model_selection import GroupKFold
    idx = np.arange(n)
    return [(idx[tr], idx[te]) for tr, te in GroupKFold(min(k, n)).split(idx, groups=idx)]


def auc_pairs(neg, pos):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return M8._auc_rank(y, np.r_[neg, pos])


def score_types(model, F, idx, types):
    return {t: model.predict_proba(F[t][idx])[:, 1] for t in types if t in F}


def select_config(contrast, FV, photos_idx, groups, k):
    """Grouped CV over photos_idx for every (view, C); FV: view -> type -> features. -> (view, C, table)."""
    table = {}
    for v in VIEWS:
        F = FV[v]
        for C in C_GRID:
            sc = {t: np.full(len(groups), np.nan) for t in F}
            for tr, te in _folds(len(photos_idx), k):
                tri, tei = photos_idx[tr], photos_idx[te]
                X, y, _ = training_set(contrast, F, tri, groups)
                m = make_model(C).fit(X, y)
                for t, s in score_types(m, F, tei, F.keys()).items():
                    sc[t][tei] = s
            table[(v, C)] = own_task_auc(contrast, sc, photos_idx)
    best = sorted(table, key=lambda vc: (-round(table[vc], 10), vc[1], VIEWS.index(vc[0])))[0]
    return best[0], best[1], {f"{v}|{C}": round(a, 4) for (v, C), a in table.items()}


def nested_oof(contrast, FV, groups, k_outer=5, k_inner=4):
    """Nested grouped CV on S. -> OOF scores per view for every image type (each photo scored by the outer model whose
    (view, C) was chosen by the inner CV), and the per-fold choices."""
    n = len(groups)
    oof = {v: {t: np.full(n, np.nan) for t in FV[v]} for v in VIEWS}
    chosen = []
    for tr, te in _folds(n, k_outer):
        v, C, _ = select_config(contrast, FV, tr, groups, k_inner)
        X, y, _ = training_set(contrast, FV[v], tr, groups)
        m = make_model(C).fit(X, y)
        for vv in VIEWS:                                 # the outer model is applied in ITS view; other views stay nan
            if vv == v:
                for t, s in score_types(m, FV[v], te, FV[v].keys()).items():
                    oof[v][t][te] = s
        chosen.append({"view": v, "C": C, "test_photos": len(te)})
    merged = {t: np.nanmax(np.stack([oof[v][t] for v in VIEWS]), 0) for t in FV[VIEWS[0]]}
    return merged, chosen


def tau_from_oof(oof_A):
    assert np.all(np.isfinite(oof_A)), "every S authentic image must have an out-of-fold score"
    return float(np.quantile(oof_A, 0.95))


# ------------------------------------------------------------------------------------------------ metrics
def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def ap(neg, pos):
    from sklearn.metrics import average_precision_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(average_precision_score(y, np.r_[neg, pos]))


class PhotoBoot:
    """Bootstrap over photo indices 0..n-1 (shared resamples => paired comparisons)."""
    def __init__(self, n, B=B, seed=0):
        self.idx = np.random.default_rng(seed).integers(0, n, (B, n))

    def stat(self, fn):
        return np.array([fn(t) for t in self.idx])

    @staticmethod
    def ci(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def binary_metrics(neg, pos, tau, boot=None):
    neg, pos = np.asarray(neg), np.asarray(pos)
    TP, FN = int(np.sum(pos >= tau)), int(np.sum(pos < tau)); FP, TN = int(np.sum(neg >= tau)), int(np.sum(neg < tau))
    tpr, fpr = TP / len(pos), FP / len(neg)
    r = {"roc_auc": round(auc_pairs(neg, pos), 4), "pr_auc": round(ap(neg, pos), 4), "tau": round(tau, 6),
         "TP": TP, "FN": FN, "FP": FP, "TN": TN, "tpr": round(tpr, 4), "fpr": round(fpr, 4),
         "tpr_wilson95": wilson(TP, len(pos)), "fpr_wilson95": wilson(FP, len(neg)), "balanced_accuracy": round((tpr + 1 - fpr) / 2, 4),
         "n_neg": len(neg), "n_pos": len(pos)}
    if boot is not None and len(neg) == len(pos):                 # paired per photo
        r["roc_auc_ci95"] = boot.ci(boot.stat(lambda t: auc_pairs(neg[t], pos[t])))
        r["pr_auc_ci95"] = boot.ci(boot.stat(lambda t: ap(neg[t], pos[t]) if len(set(t)) > 1 else np.nan))
        r["balanced_accuracy_ci95"] = boot.ci(boot.stat(lambda t: (np.mean(pos[t] >= tau) + 1 - np.mean(neg[t] >= tau)) / 2))
        r["tpr_boot95"] = boot.ci(boot.stat(lambda t: np.mean(pos[t] >= tau)))
        r["fpr_boot95"] = boot.ci(boot.stat(lambda t: np.mean(neg[t] >= tau)))
    return r


def p_auc_gt_half(neg, pos, boot):
    a = boot.stat(lambda t: auc_pairs(neg[t], pos[t]))
    return float((1 + np.sum(a <= 0.5)) / (len(a) + 1))


def p_fpr_increase_less(negTV, stTV, tauTV, negTF, stTF, tauTF, boot):
    d = boot.stat(lambda t: (np.mean(stTV[t] >= tauTV) - np.mean(negTV[t] >= tauTV)) - (np.mean(stTF[t] >= tauTF) - np.mean(negTF[t] >= tauTF)))
    return float((1 + np.sum(d >= 0)) / (len(d) + 1)), boot.ci(d)


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return round(float(r.statistic if hasattr(r, "statistic") else r[0]), 4)


# ------------------------------------------------------------------------------------------------ criteria and verdict
def criteria(c1, c2, c3, c4, c5, c6):
    """Each argument: list over seeds of booleans (already computed by the runner from the pre-registered rules)."""
    c = {"C1": all(c1), "C2": all(c2), "C3": all(c3), "C4": all(c4), "C5": all(c5), "C6": all(c6)}
    if not (c["C1"] and c["C2"]):
        v = "NOT SUPPORTED"
    elif all(c.values()):
        v = "SUPPORTED (pilot level)"
    else:
        v = "PARTIAL"
    failed = [k for k, ok in c.items() if not ok]
    note = []
    if v == "PARTIAL" and not c["C3"]:
        note.append("C3 failed: this is NOT evidence that aligned training can replace F2 training")
    note.append("no verdict approves CP2 or Phase 3; the F2 gate is unchanged")
    return {"criteria": c, "verdict": v, "failed": failed, "notes": note}
