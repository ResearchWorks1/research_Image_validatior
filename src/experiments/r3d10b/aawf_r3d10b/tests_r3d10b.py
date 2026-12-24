"""Tests for R3-D10-b (no downloads; real VAEs/LPIPS are exercised only in the Colab self-check cell). python -m aawf_r3d10b.tests_r3d10b
SIMULATED components are labelled: StandInAE / stand_in_distance are NOT VAEs and never produce results."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import cv2
import numpy as np
from PIL import Image

from aawf_r3d10b import core as D, recon as RC, runner as RN
from aawf_r3d8 import mitigation as M8

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


def img(seed, h=200, w=264):
    r = np.random.default_rng(seed)
    x = cv2.resize(r.integers(0, 255, (16, 20, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    return np.clip(x + r.normal(0, 5, x.shape), 0, 255).astype(np.uint8)


def fake_photos(root, n=12):
    """photo dicts with real JPEG sources (E1 needs the source tables) and stand-in F / V images on disk."""
    gens = (["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"] * n)[:n]; out = []
    for i in range(n):
        g = f"coco:{9000 + i}"; d = os.path.join(root, "img"); os.makedirs(d, exist_ok=True)
        a = img(i); Image.fromarray(a).save(os.path.join(d, f"{i}_A.jpg"), "JPEG", quality=90)
        f = cv2.GaussianBlur(img(100 + i), (0, 0), 1.2); Image.fromarray(f).save(os.path.join(d, f"{i}_F__e1.jpg"), "JPEG", quality=90)
        Image.fromarray(f).save(os.path.join(d, f"{i}_F__native.png"))
        Image.fromarray(cv2.GaussianBlur(a, (0, 0), 0.7)).save(os.path.join(d, f"{i}_V.jpg"), "JPEG", quality=90)
        out.append({"group": g, "gen": gens[i], "split": "training", "A": f"img/{i}_A.jpg", "F": f"img/{i}_F__e1.jpg", "V": f"img/{i}_V.jpg"})
    return out


@test
def frozen_config_hash_and_refusal():
    assert D.config_sha256() == D.CONFIG_SHA256 == "8e0b448a2068b778015926e507133171451c67dd283424d0628541b7f033c272"
    import hashlib
    v1 = json.loads(open(D._V1_PATH, encoding="utf-8").read())
    assert hashlib.sha256(open(D._V1_PATH, encoding="utf-8").read().encode()).hexdigest() == D.V1_CONFIG_SHA256 == "cbdceb600f57aaadda091093de19a8e9cdde74f48e842a9386b2bf2fb7e9ae90"
    for k in v1:                                                         # erratum E1 changes only version + threshold (+ the erratum block)
        if k not in ("version", "threshold"):
            assert D.CFG[k] == v1[k], f"{k} changed by the erratum"
    assert set(D.CFG) - set(v1) == {"erratum"} and D.CFG["erratum"]["supersedes_config_sha256"] == D.V1_CONFIG_SHA256
    c = D.CFG["criteria"]
    assert c["B1"] == {"min_auc": 0.75, "min_ci_lower": 0.65, "min_tpr": 0.40, "max_fpr": 0.10, "gens": ["pixart_sigma_512", "sd35_medium"]}
    assert c["B2"]["min_auc"] == 0.70 and c["B2"]["min_ci_lower"] == 0.60 and c["B3"]["min_auc"] == 0.65 and c["B3"]["min_ci_lower"] == 0.55
    assert D.ALPHA == 0.05 and D.ALPHA_DIAG == 0.10
    for attr, txt in (("_CFG_PATH", D.config_text().replace("0.75", "0.70", 1)), ("_V1_PATH", open(D._V1_PATH, encoding="utf-8").read().replace("0.75", "0.70", 1))):
        old = getattr(D, attr)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "config.json"); open(p, "w", encoding="utf-8").write(txt)
            setattr(D, attr, p)
            try:
                D.verify_config(); raise AssertionError(f"altered config accepted ({attr})")
            except AssertionError as e:
                assert "frozen config v2" in str(e) or "preserved v1 config" in str(e), str(e)
            finally:
                setattr(D, attr, old)


@test
def decoder_banks_identical_per_photo_and_flux_held_out():
    for g in ("sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"):
        b = D.bank_cross(g)
        assert D.OWN[g] not in b and len(b) == 2 and set(b) < set(D.BANK)
    assert D.HELD_OUT_AE not in D.bank_deploy() and D.HELD_OUT_AE not in D.bank_cross("flux1_schnell")
    Dm = {a: {"A1": np.array([1.0, 2.0]), "F_e1": np.array([0.5, 0.4])} for a in D.BANK}
    Dm["sdxl_vae"]["F_e1"] = np.array([0.01, 0.4])                     # own decoder of photo 0 reconstructs F perfectly
    ph = [{"gen": "sdxl_base_1_0"}, {"gen": "pixart_sigma_512"}]
    s = RN.scores(Dm, ph, "cross", "F_e1"); sd = RN.scores(Dm, ph, "deploy", "F_e1")
    assert s[0] == -0.5 and sd[0] == -0.01, "cross excludes the own decoder; deploy includes the full bank"
    assert RN.scores(Dm, ph, "cross", "A1")[0] == -1.0, "the same bank scores the authentic image of the photo"


@test
def variants_identical_processing_and_matched_jpeg():
    with tempfile.TemporaryDirectory() as root:
        p = fake_photos(root, 3)[0]
        V = D.variants(p, root, "S")
        need = {"A1", "F_e1", "V", "A1b0.4", "Fb0.4", "A1b0.8", "Fb0.8"} | {f"A1~{c}" for c in D.ROBUST} | {f"F~{c}" for c in D.ROBUST} \
            | {f"A@{c}" for c in D.F1_MATCHED} | {f"F@{c}" for c in D.F1_MATCHED} | {"F_native"}
        assert need <= set(V), need - set(V)
        from aawf_r3d9 import core as K9
        dec = K9.load(root, p["A"]); e1 = lambda x: K9.reencode_e1(x, os.path.join(root, p["A"]))
        assert np.array_equal(V["A1b0.8"], e1(cv2.GaussianBlur(dec, (0, 0), 0.8))) and np.array_equal(V["Fb0.8"], e1(cv2.GaussianBlur(V["F_e1"], (0, 0), 0.8)))
        assert float(np.abs(V["A1"].astype(float) - dec).mean()) < 1.5, "A1 = E1 with the source tables (matched history)"
        from aawf_f1 import core as F1
        assert np.array_equal(V["F~jpeg60"], F1.degrade(V["F_e1"], "jpeg60", p["group"]))


@test
def threshold_rule_and_cross_fit():
    s = np.arange(100.0)
    assert np.sum(s >= D.tau_rule(s)) == 5, "primary alpha 0.05: k = floor(0.05 * 100) = 5 training scores flagged"
    assert np.sum(s >= D.tau_rule(s, D.ALPHA_DIAG)) == 10, "diagnostic alpha 0.10"
    assert np.sum(np.arange(95.0) >= D.tau_rule(np.arange(95.0))) == 4, "k = floor(0.05 * 95) = 4 (finite-sample floor)"
    assert np.sum(np.arange(19.0) >= D.tau_rule(np.arange(19.0))) == 0, "k = 0: nothing flagged, tau just above the maximum"
    t = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2.0]); assert np.sum(t >= D.tau_rule(t, 0.2)) == 0, "ties with s_(k+1) are never flagged"
    t2 = np.array([5.0] + [1.0] * 30); assert np.sum(t2 >= D.tau_rule(t2, 0.1)) == 1, "tied block below the k-th score: only the strictly higher score"
    sn = np.r_[np.arange(100.0), np.nan, np.inf, -np.inf]
    assert D.tau_rule(sn) == D.tau_rule(np.arange(100.0)), "non-finite scores are excluded before sorting"
    for bad in ([], [np.nan, np.nan]):
        try:
            D.tau_rule(np.array(bad, float)); raise AssertionError("empty training set accepted")
        except ValueError:
            pass
    g = [f"coco:{i}" for i in range(50)]; sc = np.random.default_rng(0).normal(0, 1, 50)
    tau = RN.cross_fit_tau(sc, g); f = D.folds(g)
    for j in range(5):
        assert np.allclose(tau[f == j], D.tau_rule(sc[f != j], 0.05)), "threshold of a fold uses only the other folds, primary alpha 0.05"
    td = RN.cross_fit_tau(sc, g, D.ALPHA_DIAG)
    assert np.all(td <= tau), "the alpha 0.10 diagnostic threshold is never above the primary alpha 0.05 threshold"


@test
def alpha05_primary_alpha10_diagnostic_on_continuous_scores():
    """threshold-specific: continuous authentic scores, perfectly separated classes, the real cross-fit folds. The primary alpha 0.05 operating
    point keeps the observed B1 FPR within 0.10 in every seed; the alpha 0.10 diagnostic is reported but never used by a criterion."""
    keys = ["A1", "F_e1", "V", "A1b0.4", "Fb0.4", "A1b0.8", "Fb0.8"] + [f"A1~{c}" for c in D.ROBUST] + [f"F~{c}" for c in D.ROBUST]
    n = 119; ph = [{"group": f"coco:{i}", "gen": ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"][i % 3]} for i in range(n)]
    diag_fail, prim = 0, []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        Dm = {a: {k: rng.normal(0.6 if (k.startswith("F") or k == "V") else 1.0, 0.05, n) for k in keys} for a in D.BANK}
        R = RN.analyse_S(Dm, ph); R.pop("_S"); R.pop("_tau")
        b, d = R["B1_primary_cross"], R["alpha10_DIAGNOSTIC"]["B1_primary_cross"]
        assert b["alpha"] == 0.05 and d["alpha"] == 0.10 and R["threshold_rule"]["primary_alpha"] == 0.05
        assert b["auc"] == 1.0 and b["fpr"] <= 0.10 and b["FP"] <= d["FP"], (seed, b, d)
        assert {"FP", "TN", "TP", "FN", "fpr_wilson95", "tpr_wilson95"} <= set(b), "exact counts and Wilson intervals reported"
        assert RN.criteria(R)["criteria"]["B1"], "primary operating point decides B1"
        diag_fail += d["fpr"] > 0.10; prim.append(b["fpr"])
    NOTES["alpha05_vs_alpha10"] = {"primary_fpr_by_seed": prim, "alpha10_diag_fpr_over_0.10_in_seeds": int(diag_fail)}


@test
def second_look_thresholds_fitted_on_training_only():
    """C (and X) use thresholds fixed from ALL S training scores, stored in S_results.json before the freeze; C scores never set a threshold."""
    with tempfile.TemporaryDirectory() as root:
        ph = fake_photos(root, 12); out = os.path.join(root, "out")
        RN.write_config(out)
        get = lambda nm: RC.StandInAE({"sdxl_vae": 0.5, "pixart_sigma_vae": 0.8, "sd35_medium_vae": 1.1}[nm])
        RN.score_set(out, "S", ph, root, D.BANK, get, RC.stand_in_distance, log=lambda *a: None)
        fz, R = RN.selection(out, ph)
        T = json.load(open(os.path.join(out, "S_results.json")))["thresholds_for_C_X"]
        S_A1 = RN.scores(RN.load_scores(out, "S", ph, D.BANK), ph, "cross", "A1")
        assert T["primary"]["cross"] == RN.fixed_tau(S_A1, 0.05) and T["diagnostic"]["cross"] == RN.fixed_tau(S_A1, 0.10)
        C = [dict(p, split="validation") for p in fake_photos(os.path.join(root, "c"), 9)]
        for p in C:
            p["A"], p["F"], p["V"] = (os.path.join("c", p[k]) for k in ("A", "F", "V"))
        RN.score_set(out, "C", C, root, D.BANK, get, RC.stand_in_distance, log=lambda *a: None)
        CR = RN.second_look(out, "C", C, "test")
        Dc = RN.load_scores(out, "C", C, D.BANK); sc = RN.scores(Dc, C, "cross", "A1")
        prim = np.isin([p["gen"] for p in C], D.PRIMARY_GENS)
        assert CR["B1_primary_cross"]["FP"] == int(np.sum(sc[prim] >= T["primary"]["cross"])), "C FP counted at the S threshold"
        assert CR["alpha10_DIAGNOSTIC"]["B1_primary_cross"]["FP"] == int(np.sum(sc[prim] >= T["diagnostic"]["cross"]))
        assert "fixed from all S" in CR["threshold_rule"]["source"]
        RN.require_freeze(out)                                           # second look never touches the frozen files


@test
def real_vae_selfcheck_logic():
    """the Colab real-VAE check (finite reconstruction, PSNR >= 18 dB) on SIMULATED encode/decode objects: identity passes, noise fails."""
    try:
        import torch
    except Exception:
        NOTES["vae_selfcheck"] = "NOT RUN (torch missing)"; return
    class _Out:
        def __init__(self, v): self.sample = v; self.latent_dist = self
        def mode(self): return self.sample
    class FakeVAE:
        def __init__(self, noise): self.noise = noise
        def encode(self, x): return _Out(x)
        def decode(self, z): return _Out(z if self.noise == 0 else torch.rand_like(z) * 2 - 1)
    im = img(3, 61, 77)                                                  # odd size: exercises reflect padding to a multiple of 8
    ok = RC.ae_selfcheck(FakeVAE(0), im, "cpu"); bad = RC.ae_selfcheck(FakeVAE(1), im, "cpu")
    assert ok["ok"] and ok["finite"] and ok["psnr_db"] > 60, ok
    assert not bad["ok"] and bad["psnr_db"] < 12, bad
    NOTES["vae_selfcheck"] = {"identity_psnr": ok["psnr_db"], "noise_psnr": bad["psnr_db"], "min": RC.MIN_SELFCHECK_PSNR}


@test
def stand_in_scoring_resumable_and_patch_maps():
    with tempfile.TemporaryDirectory() as root:
        ph = fake_photos(root, 6); out = os.path.join(root, "out"); calls = []
        get = lambda name: (calls.append(name), RC.StandInAE({"sdxl_vae": 0.5, "pixart_sigma_vae": 0.8, "sd35_medium_vae": 1.1}[name]))[1]
        RN.score_set(out, "S", ph, root, D.BANK, get, RC.stand_in_distance, log=lambda *a: None)
        n1 = len(calls)
        RN.score_set(out, "S", ph, root, D.BANK, get, RC.stand_in_distance, log=lambda *a: None)
        assert n1 == 3 and len(calls) == 3, "second call must resume without reloading any decoder"
        Dm = RN.load_scores(out, "S", ph, D.BANK)
        assert all(np.all(np.isfinite(Dm[a]["A1"])) for a in D.BANK)
        with np.load(os.path.join(out, "scores", "S", f"{ph[0]['group'].replace(':', '_')}__sdxl_vae.npz")) as z:
            assert z["map|A1"].ndim == 2
    m = np.arange(64 * 96, dtype=float).reshape(64, 96)
    pm = RC.patch_means(m); assert pm.shape == (2, 3) and np.isclose(pm[0, 0], m[:32, :32].mean())


@test
def analysis_criteria_and_verdicts_on_planted_distances():
    rng = np.random.default_rng(1); n = 90
    ph = [{"group": f"coco:{i}", "gen": ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"][i % 3]} for i in range(n)]
    keys = ["A1", "F_e1", "V", "A1b0.4", "Fb0.4", "A1b0.8", "Fb0.8"] + [f"A1~{c}" for c in D.ROBUST] + [f"F~{c}" for c in D.ROBUST]
    def make(sep, tied_auth):
        Dm = {}
        for a in D.BANK:
            Dm[a] = {}
            for k in keys:
                ai = k.startswith("F") or k == "V"
                # authentic distances tied (ties are never flagged by the tau rule) so the verdict wiring is tested independently of the
                # sampling noise of the held-out FPR (the alpha 0.05 operating point is tested separately on continuous scores)
                Dm[a][k] = np.full(n, 1.0) if (tied_auth and not ai) else rng.normal(1.0 - (sep if ai else 0.0), 0.1, n)
        return Dm
    R = RN.analyse_S(make(0.4, True), ph); R.pop("_S"); R.pop("_tau")
    V = RN.criteria(R)
    assert V["verdict"] == "AEROBLADE-STYLE SUPPORTED (exploratory)", V
    R2 = RN.analyse_S(make(0.0, False), ph); R2.pop("_S"); R2.pop("_tau")
    assert RN.criteria(R2)["verdict"] == "NOT SUPPORTED"
    assert "equal blur is a processing control" in V["notes"][0]
    NOTES["planted_B1"] = R["B1_primary_cross"].get("auc")


@test
def freeze_resume_and_tamper():
    with tempfile.TemporaryDirectory() as root:
        ph = fake_photos(root, 9); out = os.path.join(root, "out")
        RN.write_config(out)
        RN.score_set(out, "S", ph, root, D.BANK, lambda nm: RC.StandInAE(0.6), RC.stand_in_distance, log=lambda *a: None)
        fz, R = RN.selection(out, ph)
        fz2, _ = RN.selection(out, ph)
        assert fz == fz2
        p = os.path.join(out, "verdict.json"); j = json.load(open(p)); j["verdict"] = "AEROBLADE-STYLE SUPPORTED (exploratory)"; json.dump(j, open(p, "w"))
        try:
            RN.require_freeze(out); raise AssertionError("tamper accepted")
        except AssertionError as e:
            assert "changed after the freeze" in str(e)
        try:
            M8.write_lock(os.path.join(out, "freeze.json"), {"x": 1}); raise AssertionError("freeze rewritten")
        except RuntimeError:
            pass


@test
def real_lpips_layer2_if_available():
    """Real LPIPS is installed on Colab (pinned). On the laptop it may be absent: the check is then recorded as NOT RUN here."""
    try:
        import lpips  # noqa: F401
        import torch
    except Exception:
        NOTES["real_lpips"] = "NOT RUN on this machine (lpips not installed); verified in the Colab self-check cell"
        return
    m = RC.LPIPS2(device="cpu")
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    d0 = m(x, x); d1 = m(x, (x + 0.3 * torch.randn_like(x)).clamp(-1, 1))
    full = m.m(x, (x + 0.3 * torch.randn_like(x)).clamp(-1, 1), retPerLayer=True)
    assert float(d0.mean()) < 1e-9 and float(d1.mean()) > 0 and len(full[1]) == 5
    NOTES["real_lpips"] = "layer-2 distance computed with the real lpips package"


def main():
    for name, st, msg in RESULTS:
        print(f"[{st}] {name}" + (f"\n{msg}" if msg else ""))
    for k, v in NOTES.items():
        print(f"[note] {k}: {json.dumps(v, default=str)[:300]}")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
