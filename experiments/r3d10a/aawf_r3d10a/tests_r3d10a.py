"""Tests for R3-D10-a (no data, no network).   python -m aawf_r3d10a.tests_r3d10a"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import traceback

import cv2
import numpy as np
from PIL import Image

from aawf_r3d10a import core as D, runner as RN
from aawf_r3d8 import mitigation as M8
from aawf_r3d9 import core as K9

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


def img(seed, h=320, w=384):
    r = np.random.default_rng(seed)
    x = cv2.resize(r.integers(0, 255, (20, 24, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    return np.clip(x + r.normal(0, 5, x.shape), 0, 255).astype(np.uint8)


def jpeg(x, q):
    b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


@test
def config_numbers_and_rules():
    C = D.CRIT
    assert C["L1"] == {"min_auc": 0.75, "min_ci_lower": 0.65} and C["L3"] == {"min_auc": 0.70, "min_ci_lower": 0.55}
    assert C["L2"]["min_auc_matched"] == 0.70 and C["L2"]["min_ci_lower_matched"] == 0.55 and C["L2"]["min_auc_original_on_matched"] == 0.60
    assert C["L2"]["max_blur_fpr_increase"] == 0.10 and C["L2"]["max_kernel_control_auc"] == 0.60 and C["L2"]["min_matchable_photos"] == 80
    assert C["L4"] == {"min_auc": 0.75, "min_ci_lower": 0.60, "min_tpr": 0.40, "max_fpr": 0.10}
    assert C["L5"] == {"min_decoder_auc": 0.65, "min_family_auc": 0.60} and C["L6"] == {"min_auc": 0.65, "max_fpr_increase": 0.10, "max_abs_fpr": 0.15}
    assert C["L7"] == {"alpha": 0.01, "n_permutations": 999} and C["L8"] == {"max_d8_excess": 0.05}
    assert D.PRIMARY_TRANSFER_GENS == ["pixart_sigma_512", "sd35_medium"] and D.SIGMA_GRID[0] == 0.30 and D.SIGMA_GRID[-1] == 0.80
    assert "DECODER-DEPENDENT" in D.CONFIG["verdict"]["1"] and "NOT automatically justify" in D.CONFIG["verdict"]["note"]
    assert "D8" not in D.FAMILIES and D.CONFIG["features"]["LL"].startswith("primary = R1 + R2 + S1 + F1 + T1")


@test
def reserved_conditions_refused():
    for bad in ("blur1.0", "blur1.2", "webp80", "social", "noise3", "noise8", "sharpen1"):
        try:
            D.degrade(img(0), bad, "g")
        except ValueError:
            continue
        raise AssertionError(bad)
    a = img(1); x1, x2 = D.degrade(a, "noise4", "coco:1"), D.degrade(img(2), "noise4", "coco:1")
    mid = (a > 20) & (a < 235) & (img(2) > 20) & (img(2) < 235)
    assert np.array_equal((x1.astype(int) - a)[mid], (x2.astype(int) - img(2))[mid]), "same noise field for every type of a photo"


@test
def residual_frequency_npr_and_d8_features():
    dims = D.family_dims()
    assert dims == {"R1": 30, "R2": 39, "S1": 30, "F1": 38, "T1": 15, "D8": 33}, dims
    x = img(3, 256, 256)
    fx = D.features(x)
    assert all(np.all(np.isfinite(v)) for v in fx.values())
    assert np.allclose(D.f_R2(x).sum(), 1.0)
    noisy = np.clip(x + np.random.default_rng(1).normal(0, 6, x.shape), 0, 255).astype(np.uint8)
    assert D.f_R1(noisy)[2 * 3 + 0] > D.f_R1(x)[2 * 3 + 0] or D.f_R1(noisy)[-1] > D.f_R1(x)[-1], "noise raises residual variance"
    per = x.astype(float).copy(); per[:, ::2] += 12; per = np.clip(per, 0, 255).astype(np.uint8)
    assert D.f_F1(per)[32 + 0] > D.f_F1(x)[32 + 0] + 1.0, "period-2 column pattern raises the 1/2 cycles/pixel peak"
    nn = cv2.resize(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA), (256, 256), interpolation=cv2.INTER_NEAREST)
    assert D.f_S1(nn)[0] < 1e-9 and D.f_S1(x)[0] > 0.5, "NPR phase (0,0) residual vanishes for 2x nearest-neighbour upsampling"
    j = jpeg(x, 40)
    assert D.f_D8(j)[29] > D.f_D8(x)[29], "D8 JPEG grid strength rises after JPEG"


@test
def crops_aligned_identical_and_in_bounds():
    p1 = D.crop_positions(427, 640, "coco:5", 0); p2 = D.crop_positions(427, 640, "coco:5", 0)
    assert p1 == p2 and all(y % 8 == 0 and x % 8 == 0 and y + 256 <= 427 and x + 256 <= 640 for y, x in p1)
    assert D.crop_positions(427, 640, "coco:5", 1) != p1


@test
def symmetric_smoothness_matching_and_unmatched():
    a = img(4, 256, 256); vp = cv2.GaussianBlur(a, (0, 0), 0.5)
    e1 = lambda z: jpeg(z, 95)
    rec, im = D.match_sigmas(a, vp, e1)
    assert rec["matched"] and rec["sigma_A"] >= 0.30 and rec["sigma_V"] >= 0.30, rec
    assert rec["sigma_A"] >= rec["sigma_V"], "the sharper side needs at least as much blur"
    assert D.hf_ratio(im["S_A"]) <= rec["target"] and D.hf_ratio(im["S_V"]) <= rec["target"]
    assert set(im) == {"S_A", "S_V", "K_A2"}, "both classes processed; kernel control present"
    noise = np.random.default_rng(9).integers(0, 255, (256, 256, 3)).astype(np.uint8)       # very sharp side
    smooth = cv2.GaussianBlur(img(5, 256, 256), (0, 0), 3.0)                                  # very smooth side -> unreachable target
    rec2, im2 = D.match_sigmas(noise, smooth, e1)
    NOTES["unmatched_example"] = rec2
    assert not rec2["matched"] and rec2["sigma_A"] is None and im2 == {}, rec2


@test
def jpeg_history_control_e1_same_tables():
    with tempfile.TemporaryDirectory() as d:
        a = img(6, 240, 320); p = os.path.join(d, "a.jpg"); Image.fromarray(a).save(p, "JPEG", quality=90)
        decA = K9.load(d, "a.jpg"); a1 = K9.reencode_e1(decA, p)
        diff = float(np.abs(a1.astype(float) - decA).mean())
        NOTES["A1_minus_A_mean_abs"] = round(diff, 3)
        assert diff < 1.5, "E1 with the source tables must be near-idempotent (matched JPEG history)"


@test
def grouped_permutation_finite_sample_and_resolution():
    r = np.random.default_rng(7); n = 24; d = 6
    base = r.normal(0, 1, (n, 2, d))
    Xn, Xp = base + r.normal(0, 0.3, base.shape), base + r.normal(0, 0.3, base.shape)
    g = [f"coco:{i}" for i in range(n)]
    null = RN.permutation_null(Xn, Xp, g, 1.0, 19, "t")
    assert null["resolution"] == 0.05 and 0.05 <= null["p"] <= 1.0
    Xp2 = Xp.copy(); Xp2[..., 0] += 3.0
    sig = RN.permutation_null(Xn, Xp2, g, 1.0, 19, "t")
    assert sig["p"] == 1 / 20, sig
    NOTES["perm_null_p"] = null["p"]


def synth_X(n=45, seeds=(0,), s_sig=1.2):
    """Synthetic per-level features (total dims = 185) with a planted A1-vs-V trace, no smoothness confound."""
    r = np.random.default_rng(3)
    dim = sum(D.family_dims().values())
    gens = (["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"] * n)[:n]
    photos = [{"group": f"coco:{2000 + i}", "gen": gens[i], "decoder": K9.DECODER[gens[i]], "split": "training"} for i in range(n)]
    w = r.normal(0, 1, dim); w /= np.linalg.norm(w)
    X = {}
    for s in seeds:
        content = r.normal(0, 1, (n, 1, dim))
        for lvl, c in [("L1", 4), ("L2", 1), ("L2g", 4)] + [(f"L3_{k}", 1) for k in D.L3_CONDS]:
            types = ["A1", "V", "F_e1"] + (["A1b", "A", "Vp", "F_master", "S_A", "S_V", "K_A2"] if lvl == "L1" else [])
            for t in types:
                lab = 1.0 if t in ("V", "F_e1", "S_V", "Vp", "F_master") else 0.0
                X[f"{lvl}|{s}|{t}"] = content + lab * s_sig * w * 3 + r.normal(0, 1, (n, c, dim))
    recs = [{"matched": True, "hf_A1": 0.2, "hf_V": 0.18, "sigma_A": 0.5, "sigma_V": 0.35, "target": 0.17} for _ in range(n)]
    return X, recs, photos


@test
def end_to_end_decoder_holdouts_and_criteria():
    X, recs, photos = synth_X()
    R = RN.analyse_seed(X, recs, photos, 0, n_perm=9, log=lambda *a: None)
    dec = np.array([p["decoder"] for p in photos])
    for dname in ("vae_sdxl", "vae_pixart", "vae_sd35"):
        h = R["M6"][f"holdout_{dname}"]
        assert h["test_photos"] == int(np.sum(dec == dname)) and h["train_photos"] == len(photos) - h["test_photos"]
    assert R["M6"]["matrix_train_to_test"]["vae_sdxl->vae_sdxl"] is None and len(R["M6"]["matrix_train_to_test"]) == 9
    assert set(R["M6f"]) == {"4ch->16ch", "16ch->4ch"}
    assert R["M1"]["auc"] > 0.9 and R["M8_permutation"]["p"] == 0.1
    for f in R["_m1"]["folds"]:
        assert np.isfinite(f["tau"]) and f["C"] in D.C_GRID
    assert sorted(np.concatenate([f["test"] for f in R["_m1"]["folds"]]).tolist()) == list(range(len(photos)))
    R.pop("_m1"); R.pop("_m4")
    sc = RN.seed_criteria(R, 40)
    assert sc["L2"] == "INCONCLUSIVE", "fewer than 80 matchable photos -> INCONCLUSIVE"
    NOTES["synthetic_criteria"] = {k: v for k, v in sc.items() if k != "p"}


@test
def verdict_rules_and_qualifiers():
    base = {"L1": True, "L2": True, "L3": True, "L4": True, "L5": True, "L6": True, "L7": True, "L8": True, "p": {"T1": .001, "T2": .001, "T3": .001, "T4": .001}}
    v = RN.combine({0: dict(base), 1: dict(base), 2: dict(base)}); assert v["verdict"] == "TRACE SUPPORTED (pilot level)" and v["qualifiers"] == []
    v = RN.combine({s: dict(base, L5=False, L6=False) for s in range(3)})
    assert v["verdict"] == "TRACE SUPPORTED (pilot level)" and v["qualifiers"] == ["DECODER-DEPENDENT", "DEGRADATION-SENSITIVE"]
    assert RN.combine({s: dict(base, L4=False) for s in range(3)})["verdict"] == "TRACE PARTIAL"
    v = RN.combine({s: dict(base, L2=False) for s in range(3)}); assert v["verdict"] == "TRACE NOT SUPPORTED" and "SMOOTHNESS-CONFOUNDED" in v["qualifiers"]
    v = RN.combine({s: dict(base, L8=False) for s in range(3)}); assert "JPEG-CONFOUNDED" in v["qualifiers"]
    v = RN.combine({0: dict(base, L2="INCONCLUSIVE"), 1: dict(base), 2: dict(base)}); assert "INCONCLUSIVE CONTROL" in v["qualifiers"]
    assert RN.combine({0: dict(base, L1=False), 1: dict(base), 2: dict(base)})["verdict"] == "TRACE NOT SUPPORTED", "every seed required"


@test
def freeze_resume_and_tamper():
    X, recs, photos = synth_X(n=30)
    with tempfile.TemporaryDirectory() as out:
        d = os.path.join(out, "features", "S"); os.makedirs(d)
        for i, p in enumerate(photos):
            stem = os.path.join(d, p["group"].replace(":", "_"))
            np.savez_compressed(stem + ".npz", **{k: v[i].astype(np.float32) for k, v in X.items()})
            json.dump(recs[i], open(stem + ".match.json", "w"))
        RN.write_config(out)
        fz, R = RN.selection(out, photos, seeds=[0], n_perm=5, log=lambda *a: None)
        fz2, _ = RN.selection(out, photos, seeds=[0], n_perm=5, log=lambda *a: None)
        assert fz2 == fz and R["matching"]["matched"] == 30
        p = os.path.join(out, "verdict.json"); j = json.load(open(p)); j["verdict"] = "TRACE SUPPORTED (pilot level)"; json.dump(j, open(p, "w"))
        try:
            RN.require_freeze(out); raise AssertionError("tamper accepted")
        except AssertionError as e:
            assert "changed after the freeze" in str(e)
        try:
            M8.write_lock(os.path.join(out, "freeze.json"), {"x": 1}); raise AssertionError("freeze rewritten")
        except RuntimeError:
            pass


def main():
    for name, st, msg in RESULTS:
        print(f"[{st}] {name}" + (f"\n{msg}" if msg else ""))
    for k, v in NOTES.items():
        print(f"[note] {k}: {json.dumps(v, default=str)}")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
