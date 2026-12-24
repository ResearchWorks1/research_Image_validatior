"""Tests for the R3-D8 investigation code (no data, no network, no model downloads).

    python -m aawf_r3d8.tests_r3d8        (with ai_detection_module importable)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import cv2
import numpy as np

from aawf_r3d8 import mitigation as M

RESULTS, NOTES = [], {}


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception:
        RESULTS.append((fn.__name__, "FAIL", traceback.format_exc()))
    return fn


def scene(seed, h=256, w=256, smooth=False, noise=3.0):
    r = np.random.default_rng(seed)
    img = cv2.resize(r.integers(0, 255, (12, 12, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)
    if not smooth:
        img += r.normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


class FakeClip:
    def images(self, rgbs):
        v = np.stack([cv2.resize(x, (4, 4)).reshape(-1).astype(float) + 1 for x in rgbs])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def texts(self, t):
        v = np.ones((len(t), 48)); return v / np.linalg.norm(v, axis=1, keepdims=True)


def toy_set(n_pairs=30, gens=("sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"), split="training"):
    recs = []
    for i in range(n_pairs):
        g = gens[i % len(gens)]
        for y in (0, 1):
            recs.append({"sample_id": f"{'F' if y else 'A'}/{i}", "y": y, "group": f"coco:{i}", "generator": g, "split": split,
                         "prompt": "a scene", "tile": scene(1000 * y + i, smooth=bool(y))})
    return {"name": "toy", "recs": recs, "y": np.array([x["y"] for x in recs]), "groups": [x["group"] for x in recs],
            "gens": np.array([x["generator"] for x in recs])}


@test
def config_is_valid_gate_unchanged_and_reserved_blur_excluded():
    assert M.validate_config()
    assert M.CONFIG["gate"]["threshold"] == 0.65
    assert all(o["sigma"] < 1.0 for a in M.ARMS for o in a["p"] + a["a"] if o["op"] == "blur")
    bad = json.loads(json.dumps(M.CONFIG)); bad["arms"] = bad["arms"] + [{"id": "Bx", "p": [{"op": "blur", "sigma": 1.2}], "a": []}]
    try:
        M.validate_config(bad); raise AssertionError("blur 1.2 accepted")
    except AssertionError as e:
        assert "reserved" in str(e)
    assert len(M.ARMS) == 32 and M.ARM["K2-P"]["p"] == [{"op": "downscale", "factor": 0.5}, {"op": "colour_norm"}, {"op": "noise_floor", "target": 4}]
    NOTES["arms"] = {"n": len(M.ARMS), "evaluations_per_set": sum(len(a["seeds"]) for a in M.ARMS), "config_sha256": M.config_sha256()}


@test
def seeds_are_deterministic_distinct_and_label_free():
    assert M.seed_of("a", 1, "x") == M.seed_of("a", 1, "x") != M.seed_of("a", 2, "x")
    import inspect
    assert "y" not in inspect.signature(M.views).parameters and "label" not in inspect.signature(M.views).parameters
    img = scene(1)
    for a in M.ARMS:
        f1, s1, _ = M.views(img, a, 0, "id1"); f2, s2, _ = M.views(img, a, 0, "id1")
        assert np.array_equal(f1, f2) and np.array_equal(s1, s2), a["id"]


@test
def ops_behave_as_specified():
    img = scene(2, smooth=True)
    r = np.random.default_rng(0)
    n = M.op_noise(np.full((256, 256, 3), 128, np.uint8), 4, r).astype(float) - 128
    assert 3.6 < n.std() < 4.4
    assert M.op_downscale(img, 0.5).shape[:2] == (128, 128)
    noisy = M.op_noise(np.full((256, 256, 3), 128, np.uint8), 8, np.random.default_rng(1))
    assert np.array_equal(M.op_noise_floor(noisy, 2, np.random.default_rng(2)), noisy), "already above the floor: unchanged"
    flat = np.full((256, 256, 3), 128, np.uint8)
    est = M.immerkaer(M.grey(M.op_noise_floor(flat, 4, np.random.default_rng(3))))
    assert 3.6 < est < 4.4, est
    cn = M.op_colour_norm(scene(3))
    Y = M._lum(cn.astype(float))
    assert abs(Y.mean() / 255 - 0.45) < 0.03 and abs(Y.std() / 255 - 0.22) < 0.04
    assert M.op_blur(img, 0.4).shape == img.shape and M.op_jpeg(img, 30, 50, r).shape == img.shape


@test
def immerkaer_estimates_known_noise():
    r = np.random.default_rng(0)
    for s in (2.0, 5.0, 10.0):
        g = 100 + r.normal(0, s, (300, 300))
        assert abs(M.immerkaer(g) - s) / s < 0.1, (s, M.immerkaer(g))


@test
def oof_with_same_view_equals_probe_oof():
    from ai_detection_module.data import probe
    r = np.random.default_rng(0)
    X = r.normal(size=(60, 5)); y = np.r_[np.zeros(30), np.ones(30)]; X[y == 1, 0] += 1; g = [f"g{i % 30}" for i in range(60)]
    assert np.allclose(M.oof_fit_score(X, X, y, g), probe.oof_scores(X, y, g))


@test
def a_kind_arm_is_scored_on_untreated_images():
    img = scene(4)
    f, s, t = M.views(img, M.ARM["N8-A"], 0, "x")
    assert s is img, "score view of an A-only arm must be the untreated tile"
    hits = sum(M.views(img, M.ARM["N8-A"], 0, f"id{i}")[2] for i in range(200))
    assert 70 < hits < 130, hits                                   # p = 0.5
    f, s, t = M.views(img, M.ARM["K3-PA"], 0, "x")
    assert not np.array_equal(s, img)                              # P part also at inference


@test
def rank_auc_equals_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(3)
    for _ in range(20):
        y = r.integers(0, 2, 50); s = np.round(r.random(50), 1)
        if len(np.unique(y)) == 2:
            assert abs(M._auc_rank(y, s) - roc_auc_score(y, s)) < 1e-12


@test
def holm_and_paired_bootstrap():
    H = M.holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)
    assert abs(H["a"]["p_holm"] - 0.03) < 1e-12 and abs(H["c"]["p_holm"] - 0.06) < 1e-12 and abs(H["b"]["p_holm"] - 0.06) < 1e-12
    assert H["a"]["reject"] and not H["b"]["reject"]
    y = np.r_[np.zeros(40), np.ones(40)]; s = np.random.default_rng(0).random(80) + y * 0.3
    b = M.Boot([f"g{i % 40}" for i in range(80)], B=300)
    p = b.paired(y, s, s)
    assert p["delta_ci95"] == [0.0, 0.0] and p["p_one_sided"] == 1.0


@test
def selection_guard_refuses_validation_test_and_flux_rows():
    assert M.guard_selection(toy_set())
    for split, gens in (("validation", ("sdxl_base_1_0",)), ("testing_candidate", ("sdxl_base_1_0",)), ("training", ("flux1_schnell",))):
        try:
            M.guard_selection(toy_set(4, gens=gens, split=split)); raise RuntimeError("accepted")
        except AssertionError:
            pass
    rows = [{"image_class": "F", "generator": g, "split": s, "sample_id": f"{g}{s}", "paired_with": "a"}
            for g in M.TRAIN_GENS + [M.HELDOUT] for s in ("training", "validation", "testing_candidate")]
    S, C, X, _ = M.partitions(rows)
    assert all(r["split"] == "training" and r["generator"] in M.TRAIN_GENS for r in S)
    assert all(r["split"] == "validation" for r in C) and all(r["generator"] == M.HELDOUT for r in X)
    assert not any(r["split"] == "testing_candidate" for r in S + C)


@test
def lock_is_write_once_and_required():
    with tempfile.TemporaryDirectory() as d:
        p, sp = os.path.join(d, "selection_frozen.json"), os.path.join(d, "selection_frozen.sha256")
        try:
            M.require_lock(p, sp); raise RuntimeError("no lock accepted")
        except AssertionError:
            pass
        h = M.write_lock(p, {"chosen": "D0.5-P", "locked_utc": "t1"})
        open(sp, "w").write(h)
        assert M.write_lock(p, {"chosen": "D0.5-P", "locked_utc": "t2"}) == h          # identical content: no-op
        try:
            M.write_lock(p, {"chosen": "N2-P"}); raise RuntimeError("relock accepted")
        except RuntimeError as e:
            assert "DIFFERENT" in str(e)
        assert M.require_lock(p, sp)["chosen"] == "D0.5-P"
        open(p, "a").write(" ")
        try:
            M.require_lock(p, sp); raise RuntimeError("tampered lock accepted")
        except AssertionError:
            pass


@test
def criteria_and_choice_rule():
    def met(auc, p, cos=0.99, cap=0.0, pc=0.8, ci_lo=0.5, psnr=40.0, lep=None):
        return {"probe10": {"auc": auc, "vs_B0": {"p_one_sided": p}, "per_generator": {"g": {"ci95": [ci_lo, 0.9]}}},
                "semantic": {"clip_cos_median": cos, "caption_delta_mean": cap, "psnr_db": psnr}, "probeC": {"auc": pc}, "lep": lep}
    b0 = {"probeC": {"auc": 0.82}, "lep": {"applicable": True, "ai": {"auc": 0.70, "small_auc": 0.68}}}
    lep_ok = {"applicable": True, "ai": {"auc": 0.68, "small_auc": 0.66}}
    lep_bad = {"applicable": True, "ai": {"auc": 0.60, "small_auc": 0.66}}
    res = {"D0.5-P": {0: met(0.60, 0.0005, psnr=30, lep=lep_ok)},
           "CN-P": {0: met(0.62, 0.0005, psnr=35, lep=lep_ok)},
           "N8-P": {s: met(0.55, 0.0005, psnr=36, lep=lep_bad) for s in M.SEEDS},       # destroys local evidence (A8)
           "N1-A": {s: met(0.64 if s else 0.70, 0.0005, psnr=50) for s in M.SEEDS},     # one seed fails A1
           "B0.4-P": {0: met(0.60, 0.0005, ci_lo=0.70, psnr=45, lep=lep_ok)},           # a generator significantly above gate (A7)
           "CJ0.2-A": {s: met(0.60, 0.0005, cos=0.90, psnr=44) for s in M.SEEDS},       # semantics (A4)
           "Q30-50-P": {s: met(0.60, 0.0005, pc=0.70, psnr=33, lep=lep_ok) for s in M.SEEDS},  # probe-C drop (A5)
           "D0.75-P": {0: met(0.60, 0.2, psnr=38, lep=lep_ok)}}                       # not significant after Holm (A2)
    c = M.criteria(res, b0)
    assert c["D0.5-P"]["candidate"] and c["CN-P"]["candidate"]
    assert not c["N8-P"]["criteria"]["A8"] and not c["N1-A"]["criteria"]["A1"] and not c["B0.4-P"]["criteria"]["A7"]
    assert not c["CJ0.2-A"]["criteria"]["A4"] and not c["Q30-50-P"]["criteria"]["A5"] and not c["D0.75-P"]["criteria"]["A2"]
    assert M.choose(c) == "CN-P"                                                       # highest PSNR among candidates
    assert M.choose({k: {**v, "candidate": False} for k, v in c.items()}) is None


@test
def confirmation_rule():
    ok = {0: {"auc": 0.6, "ci95": [0.45, 0.75]}}
    assert M.confirmation_status(ok, {0: {"auc": 0.6}}) == "CONFIRMED"
    assert M.confirmation_status(ok, {0: {"auc": 0.7}}) == "INCONCLUSIVE"
    assert M.confirmation_status({0: {"auc": 0.8, "ci95": [0.66, 0.9]}}, {0: {"auc": 0.6}}) == "NOT CONFIRMED"


@test
def eval_arm_end_to_end_seals_probe_r_and_finds_the_toy_cue():
    ds = toy_set(30)
    clip = FakeClip(); te = clip.texts(["a"] * len(ds["recs"]))
    m0, a0 = M.eval_arm(ds, M.ARM["B0"], 0, clip=clip, text_emb=te, B=200)
    assert m0["probe10"]["auc"] > 0.9, m0["probe10"]["auc"]                              # smooth vs noisy is a shortcut
    assert "probeR" not in json.dumps(m0) and "sealed_R_fit" in a0
    m1, _ = M.eval_arm(ds, M.ARM["N8-P"], 0, clip=clip, text_emb=te, base=a0, B=200)
    assert m1["probe10"]["auc"] <= m0["probe10"]["auc"] and "vs_B0" in m1["probe10"] and m1["semantic"]["n_treated"] == 60
    assert set(m1["probe10"]["per_generator"]) == set(M.TRAIN_GENS) and "transfer" in m1["probe10"]
    assert "without_group_smoothness" in m1["probe10"]["ablation_auc"]
    NOTES["toy"] = {"B0": m0["probe10"]["auc"], "N8-P": m1["probe10"]["auc"], "psnr_N8": m1["semantic"]["psnr_db"]}


@test
def lep_detects_a_smooth_inpainted_region_and_skips_a_only_arms():
    items = []
    for i in range(16):
        img = scene(50 + i, 512, 512, noise=6.0)
        m = np.zeros((512, 512), np.uint8); s = 64 + 8 * (i % 4); m[100:100 + 2 * s, 120:120 + 2 * s] = 255
        sm = cv2.GaussianBlur(img, (0, 0), 2.0); img[m > 0] = sm[m > 0]
        im, mk = M.lep_prepare(img, m, f"t{i}")
        items.append({"sample_id": f"t{i}", "variant": "sd2-sp", "ai": True, "mask_area": float((m > 0).mean()), "img": im, "mask": mk})
    r0 = M.lep_eval(items, M.ARM["B0"], 0, B=100)
    assert r0["applicable"] and r0["ai"]["auc"] > 0.8, r0              # B0 is the A8 reference: always computed
    assert M.lep_eval(items, M.ARM["N2-A"], 0)["applicable"] is False
    NOTES["lep_toy_auc"] = r0["ai"]["auc"]


@test
def lep_selection_is_training_only_one_per_photo_and_never_frozen():
    rows = []
    for v in ("sd2-sp", "ps-sp", "sd2-fr"):
        for i in range(60):
            for k in range(2):
                rows.append({"image_class": "P", "split": "training" if i % 5 else "testing", "variant": v, "group_id": f"coco:{i}",
                             "sample_id": f"{v}/{i}/{k}", "mask_path": "m"})
    sel = M.lep_select(rows, frozen_groups={"coco:1", "coco:2"}, per_variant=40)
    assert all(r["split"] == "training" and r["group_id"] not in {"coco:1", "coco:2"} for r in sel)
    for v in ("sd2-sp", "ps-sp", "sd2-fr"):
        g = [r["group_id"] for r in sel if r["variant"] == v]
        assert len(g) == len(set(g)) == 40


@test
def stage0_reproduction_check_logic():
    t = M.CONFIG["reproduction_target"]
    rep = {"pooled": {"probe_auc": 0.8347, "single_feature_auc": dict(t["single_feature_auc"])}, "per_generator": dict(t["per_generator"])}
    assert M.check_reproduction(rep, t)["ok"]
    rep["pooled"]["probe_auc"] = 0.84
    assert not M.check_reproduction(rep, t)["ok"]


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
