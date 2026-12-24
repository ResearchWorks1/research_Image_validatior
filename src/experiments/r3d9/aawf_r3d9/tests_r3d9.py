"""Tests for R3-D9 (no data, no network, no model downloads).   python -m aawf_r3d9.tests_r3d9"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import traceback

import numpy as np
from PIL import Image

from aawf_r3d9 import core as K, runner as RN

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


def img(seed, h=300, w=400):
    import cv2
    r = np.random.default_rng(seed)
    x = cv2.resize(r.integers(0, 255, (10, 12, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    return np.clip(x + r.normal(0, 3, x.shape), 0, 255).astype(np.uint8)


@test
def config_frozen_values_and_reserved_conditions():
    c = K.CONFIG
    assert c["criteria"]["C3"].count("0.10") == 1 and "FPR@tau <= 0.10" in c["criteria"]["C3"]
    assert K.GATE_REF == 0.65 and K.SEEDS == [0, 1, 2] and K.C_GRID == [0.01, 0.1, 1.0, 10.0]
    for bad in ("blur1.0", "webp", "social"):
        try:
            K.perturb(img(0), bad, "x", 0); raise RuntimeError("reserved perturbation accepted")
        except ValueError:
            pass
    assert "do_resize" in c["features"]["dino"]["vector"] and c["threshold"]["tau"].startswith("95th percentile")
    NOTES["config_sha256"] = K.config_sha256()


@test
def views_are_aligned_within_a_photo_and_label_free():
    a, f = img(1), img(2)
    for v in K.VIEWS:
        r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
        x1, x2 = K.view(a, v, "coco:1", 0), K.view(f, v, "coco:1", 0)
        assert x1.shape == x2.shape
    # same crop location: compare the view of an image with itself shifted content -> use identical images
    assert np.array_equal(K.view(a, "Vn", "coco:1", 0), K.view(a.copy(), "Vn", "coco:1", 0))
    assert not np.array_equal(K.view(a, "Vn", "coco:1", 0), K.view(a, "Vn", "coco:2", 0))
    import inspect
    assert set(inspect.signature(K.view).parameters) == {"img", "v", "group", "seed"}
    assert K.view(a, "Vn", "coco:1", 0).shape == (224, 224, 3) and K.view(a, "Vg", "coco:1", 0).shape == (512, 512, 3)


@test
def native_view_does_not_resample():
    a = img(3)
    r = K.rng_of("r3d9native", "coco:7", 1)
    y, x = int(r.integers(0, a.shape[0] - 223)), int(r.integers(0, a.shape[1] - 223))
    v = K.view(a, "Vn", "coco:7", 1).astype(float)
    assert np.abs(v - a[y:y + 224, x:x + 224]).mean() < 3.0           # only the JPEG step differs


@test
def perturbations_keep_size():
    a = img(4)
    for k in ("blur0.8", "down0.5", "down0.75", "jpeg60", "noise2"):
        assert K.perturb(a, k, "s", 0).shape == a.shape


@test
def reencode_e1_uses_source_tables():
    a = img(5)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.jpg"); Image.fromarray(a).save(p, "JPEG", quality=83)
        dec = np.asarray(Image.open(p).convert("RGB"))
        a1 = K.reencode_e1(dec, p)
        assert a1.shape == dec.shape and 0 < np.abs(a1.astype(float) - dec).mean() < 3


@test
def training_sets_labels_groups_and_matched_counts():
    n = 20; g = [f"coco:{i}" for i in range(n)]
    F = {t: np.random.default_rng(i).normal(size=(n, 4)) for i, t in enumerate(["A", "A1", "V", "Vp", "F"])}
    idx = np.arange(n)
    for c, nn in (("TF", 2 * n), ("TV", 2 * n), ("TV_H0", 2 * n), ("TFV", 4 * n), ("TFVm", 2 * n)):
        X, y, gg = K.training_set(c, F, idx, g)
        assert len(y) == nn and y.sum() == nn // 2, c
        assert set(gg) == set(g)
    X, y, gg = K.training_set("TV", F, idx, g)
    assert np.allclose(X[:n], F["A1"]) and np.allclose(X[n:], F["V"])
    picks = [K.tfvm_pick(x) for x in g]
    assert 0 < picks.count("AV") < n


@test
def folds_are_disjoint_and_cover_every_photo():
    for n, k in ((119, 5), (95, 4), (28, 5)):
        fs = K._folds(n, k)
        te = np.concatenate([t for _, t in fs])
        assert sorted(te.tolist()) == list(range(n))
        assert all(set(tr).isdisjoint(t) for tr, t in fs)


@test
def model_uses_balanced_weights_and_npz_predict_matches_sklearn():
    m = K.make_model(1.0)
    assert m.steps[1][1].class_weight == "balanced"
    r = np.random.default_rng(0); X = r.normal(size=(80, 6)); y = (X[:, 0] + 0.3 * r.normal(size=80) > 0).astype(int)
    m.fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.npz"); RN.save_model(p, m)
        assert np.allclose(RN.predict(RN.load_model(p), X), m.predict_proba(X)[:, 1], atol=1e-10)


@test
def threshold_is_95th_percentile_of_oof_and_refuses_missing():
    s = np.linspace(0, 1, 101)
    assert abs(K.tau_from_oof(s) - 0.95) < 1e-12 and np.mean(s >= K.tau_from_oof(s)) <= 0.06
    try:
        K.tau_from_oof(np.r_[s, np.nan]); raise RuntimeError("nan accepted")
    except AssertionError:
        pass


@test
def binary_metrics_counts_wilson_and_bootstrap():
    neg = np.r_[np.zeros(26), 0.9, 0.95]; pos = np.r_[np.ones(20), np.zeros(8) + 0.1]
    r = K.binary_metrics(neg, pos, 0.5, K.PhotoBoot(28, B=200))
    assert (r["TP"], r["FN"], r["FP"], r["TN"]) == (20, 8, 2, 26) and r["fpr"] == round(2 / 28, 4)
    lo, hi = r["fpr_wilson95"]; assert lo < 2 / 28 < hi
    assert "roc_auc_ci95" in r and "fpr_boot95" in r
    assert K.wilson(0, 28)[0] == 0.0


@test
def verdict_rules():
    T, Fa = [True] * 3, [True, False, True]
    assert K.criteria(T, T, T, T, T, T)["verdict"].startswith("SUPPORTED")
    v = K.criteria(T, T, Fa, T, Fa, T); assert v["verdict"] == "PARTIAL" and v["failed"] == ["C3", "C5"] and any("NOT evidence" in n for n in v["notes"])
    assert K.criteria(T, Fa, T, T, T, T)["verdict"] == "NOT SUPPORTED" and K.criteria(Fa, T, T, T, T, T)["verdict"] == "NOT SUPPORTED"


@test
def guards_refuse_wrong_partitions():
    ph = [{"group": "g", "split": "validation", "gen": "sdxl_base_1_0"}]
    try:
        K.guard(ph, "training", K.TRAIN_GENS); raise RuntimeError("accepted")
    except AssertionError:
        pass
    try:
        K.guard([{"group": "g", "split": "training", "gen": "flux1_schnell"}], "training", K.TRAIN_GENS); raise RuntimeError("accepted")
    except AssertionError:
        pass


@test
def dino_native_view_disables_resize_and_crop():
    seen = []

    class P:
        def __call__(self, images, return_tensors, **kw):
            seen.append(kw)
            import torch
            return {"pixel_values": torch.zeros(len(images), 3, 224, 224)}

    class Mdl:
        def __call__(self, pixel_values):
            import torch, types
            return types.SimpleNamespace(last_hidden_state=torch.ones(pixel_values.shape[0], 257, 384))

    d = K.Dino(model=Mdl(), processor=P())
    v = d.images([img(1, 224, 224)], native=True); d.images([img(1, 512, 512)], native=False)
    assert seen[0] == {"do_resize": False, "do_center_crop": False} and seen[1] == {} and v.shape == (1, 768)


def _synthetic_out(d, nS=40, nC=16, cue=3.0):
    """Features with a 'VAE trace' dim (V, Vp positive) and a 'generation' dim (F positive) partly shared."""
    gens = K.TRAIN_GENS
    S = [{"group": f"coco:{i}", "gen": gens[i % 3], "decoder": K.DECODER[gens[i % 3]], "split": "training"} for i in range(nS)]
    C = [{"group": f"coco:{1000 + i}", "gen": gens[i % 3], "decoder": K.DECODER[gens[i % 3]], "split": "validation"} for i in range(nC)]
    os.makedirs(os.path.join(d, "features"))
    for name, ph in (("S", S), ("C", C)):
        n = len(ph)
        for v in K.VIEWS:
            for s in [0]:
                r = K.rng_of("r3d9test", name, v, s)          # deterministic across processes (hash() is randomised)
                base = r.normal(size=(n, 6))
                items = {"A": base, "A1": base + 0.05 * r.normal(size=(n, 6))}
                items["V"] = base + np.c_[np.full(n, cue), np.zeros((n, 5))] + 0.3 * r.normal(size=(n, 6))
                items["Vp"] = items["V"] + 0.05 * r.normal(size=(n, 6))
                items["F"] = r.normal(size=(n, 6)) + np.c_[np.full(n, cue * 0.6), np.full(n, cue), np.zeros((n, 4))]
                if name == "C":
                    for t, pe in RN.items_for("C")[5:]:
                        items[RN.key(t, pe)] = items[t] + 0.1 * r.normal(size=(n, 6))
                arr = {}
                for k, x in items.items():
                    arr[f"clip|{k}"] = x; arr[f"P10|{k}"] = np.c_[x[:, :3], np.zeros((n, 7))] + 0.01 * r.normal(size=(n, 10)); arr[f"PR|{k}"] = x[:, :4]
                np.savez(os.path.join(d, "features", f"{name}__{v}__s{s}.npz"), **arr)
    return S, C


@test
def end_to_end_selection_freeze_validation_and_lock_on_synthetic_features():
    with tempfile.TemporaryDirectory() as d:
        S, C = _synthetic_out(d)
        RN.write_config(d)
        fz, SR = RN.selection(d, S, backbones=["clip"], seeds=[0], log=lambda *a: None)
        assert fz["primary_TV_backbone"] == "clip" and set(fz["frozen"]) == {f"{c}|clip|0" for c in K.CONTRASTS + ["TV_H0"]}
        assert SR["models"]["TV|clip|0"]["oof"]["fpr_on_S_authentic_by_construction"] <= 0.075
        assert "holdout_vae_sd35" in SR["lodo"]["TV|0"] and "holdout_arch_16ch" in SR["lodo"]["TV|0"]
        fz2, _ = RN.selection(d, S, backbones=["clip"], seeds=[0], log=lambda *a: None)   # resume: loaded, not recomputed
        assert fz2 == fz
        R, V = RN.evaluate_C(d, C)
        assert V["verdict"] in ("SUPPORTED (pilot level)", "PARTIAL", "NOT SUPPORTED") and set(V["criteria"]) == {f"C{i}" for i in range(1, 7)}
        assert set(R["hypotheses"]["holm"]) == {"H2", "H3", "H4"}
        tv = R["models"]["TV|clip|0"]
        assert {"TP", "FN", "FP", "TN", "fpr_wilson95", "pr_auc", "balanced_accuracy"} <= set(tv["E-AF"])
        assert tv["E-AV_H1"]["roc_auc"] > 0.8                       # the synthetic VAE trace is learned
        NOTES["synthetic"] = {"verdict": V["verdict"], "failed": V["failed"], "TV_E-AF": tv["E-AF"]["roc_auc"], "TV_E-AV": tv["E-AV_H1"]["roc_auc"]}
        # write-once lock and tamper detection
        try:
            RN.M8.write_lock(os.path.join(d, "freeze.json"), {"primary_TV_backbone": "dino"}); raise RuntimeError("relock accepted")
        except RuntimeError as e:
            assert "DIFFERENT" in str(e)
        np.savez(os.path.join(d, "models", "TV__clip__s0.npz"), mean=np.zeros(6), scale=np.ones(6), coef=np.zeros(6), intercept=np.zeros(1))
        try:
            RN.require_freeze(d); raise RuntimeError("tampered model accepted")
        except AssertionError as e:
            assert "frozen model changed" in str(e)
        RN.report.__name__  # report needs the untampered model: covered in the laptop dry run


@test
def evaluation_refuses_without_freeze():
    with tempfile.TemporaryDirectory() as d:
        try:
            RN.evaluate_C(d, []); raise RuntimeError("no freeze accepted")
        except AssertionError:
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
