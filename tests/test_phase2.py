"""Phase-2 data-infrastructure tests (no network, synthetic data, < 1 min, < 300 MB RAM).

    python -m ai_detection_module.tests_phase2        (laptop or Colab)
"""
from __future__ import annotations
import os
import sys
import tempfile
import traceback

import numpy as np
from PIL import Image

from ai_detection_module import labels as L
from ai_detection_module import phase2_metrics as M
from ai_detection_module.data import (tgif, nonai, registry, shortcuts, loader, progress, rejects,
                                      nonai_build, probe, opensdi, lama, fclass)
import collections

RESULTS = []


def test(fn):
    try:
        fn(); RESULTS.append((fn.__name__, "PASS", ""))
    except Exception as e:
        RESULTS.append((fn.__name__, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"))
    return fn


def photo(seed, h=240, w=320):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (np.sin(xx / 23 + seed) + np.cos(yy / 17) + 2) * 60
    img = np.stack([base, base * 0.8 + 20, 255 - base], -1) + r.normal(0, 6, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def box_mask(h=240, w=320, y0=80, y1=150, x0=110, x1=200, soft=False):
    m = np.zeros((h, w), np.uint8); m[y0:y1, x0:x1] = 255
    if soft:
        import cv2
        m = cv2.GaussianBlur(m, (0, 0), 3)
    return m


# ------------------------------------------------------------------ labels
@test
def labels_all_edit_kinds():
    m = box_mask()
    exp = {"authentic": (0, 0), "non_ai": (1, 0), "ai_spliced": (2, 0), "ai_regenerated": (2, 3), "fully_ai": (2, 2)}
    for k, (inside, outside) in exp.items():
        lab = L.pixel_label_map(m.shape, k, None if k in ("authentic", "fully_ai") else m)
        assert lab[115, 150] == inside and lab[5, 5] == outside, (k, lab[115, 150], lab[5, 5])
    assert {L.image_class(k) for k in exp} == {"authentic", "non_ai_manipulated", "partially_ai_modified", "fully_ai_generated"}


@test
def labels_ignore_band_and_soft_mask():
    lab = L.pixel_label_map((240, 320), "ai_spliced", box_mask(soft=True))
    assert (lab == L.IGNORE).mean() > 0.01
    assert lab[115, 155] == L.AI_GENERATED and lab[2, 2] == L.AUTHENTIC
    hard = L.pixel_label_map((240, 320), "non_ai", box_mask(), boundary_px=4)
    assert hard[80, 150] == L.IGNORE and hard[76, 150] == L.IGNORE and hard[85, 150] == L.NON_AI_EDIT


@test
def labels_reject_bad_inputs():
    for bad in [lambda: L.pixel_label_map((240, 320), "spliced", box_mask()),
                lambda: L.pixel_label_map((240, 320), "ai_spliced", None),
                lambda: L.pixel_label_map((100, 100), "ai_spliced", box_mask())]:
        try:
            bad(); raise AssertionError("not rejected")
        except ValueError:
            pass


@test
def patch_hard_labels_priority():
    frac = np.array([[0.7, 0.0, 0.3, 0.0], [0.6, 0.4, 0.0, 0.0], [0.9, 0.0, 0.1, 0.0],
                     [0.0, 0.0, 0.0, 1.0], [1.0, 0, 0, 0], [0.5, 0.25, 0.25, 0]], np.float32)
    y = L.hard_patch_labels(frac, np.zeros(len(frac)), edit_thresh=0.25)
    assert list(y) == [2, 1, -1, 3, 0, 2], y          # AI wins ties; small AI share -> skip


# ------------------------------------------------------------- pairing
@test
def pairing_accepts_true_pairs_rejects_wrong():
    o = photo(1); m = box_mask()
    sp = o.copy(); sp[m >= 128] = photo(2)[m >= 128]                       # spliced edit
    st, _ = tgif.change_stats(sp, o, m); ok, _ = tgif.judge("spliced", st); assert ok, st
    wrong = box_mask(y0=10, y1=60, x0=10, x1=80)                            # another object's mask
    st, _ = tgif.change_stats(sp, o, wrong); ok, _ = tgif.judge("spliced", st); assert not ok, st
    fr = np.clip(o.astype(int) + 6, 0, 255).astype(np.uint8); fr[m >= 128] = photo(3)[m >= 128]   # regenerated
    faint = o.copy(); faint[::2] = np.clip(o[::2].astype(int) + 1, 0, 255); faint[m >= 128] = photo(3)[m >= 128]
    st, _ = tgif.change_stats(faint, o, m); ok, note = tgif.judge("regenerated", st); assert ok, (note, st)   # faint regeneration (<=2 levels) still 'fr'
    st, _ = tgif.change_stats(fr, o, m); ok, note = tgif.judge("regenerated", st); assert ok, (note, st)
    st, _ = tgif.change_stats(sp, o, m); ok, _ = tgif.judge("regenerated", st); assert not ok   # spliced is not 'fr'


@test
def tgif_filename_rules():
    assert tgif.parse_edited("sd2-sp", "147518_mask_segm.png_ps_mask.png_sd2_2.png") == {"coco_id": "147518", "mask_type": "segm", "var_id": 2}
    assert tgif.parse_edited("sdxl-fr", "724_mask_bbox.png_sdxl-1024_0.png")["mask_type"] == "bbox"
    assert tgif.parse_edited("ps-sp", "1_mask_bbox.png_sd2_0.png") is None
    assert tgif.intended_mask_names("sd2-fr", "5", "segm") == ["5_mask_segm_512.png"]


# ------------------------------------------------------------- non-AI edits
@test
def nonai_edits_change_only_masked_region():
    o = photo(4); m = box_mask(); donor = photo(9, 300, 400)
    for meth in nonai.METHODS:
        e, src = nonai.make_edit(meth, o, m, seed=1, donor=donor)
        assert e.shape == o.shape and e.dtype == np.uint8
        diff = np.abs(e.astype(int) - o.astype(int)).max(2)
        alpha = nonai._alpha(m)[..., 0]
        assert (diff[alpha == 0] == 0).all(), f"{meth}: pixels changed outside the mask support"
        assert (diff[m >= 128] > 2).mean() > 0.5, f"{meth}: region barely changed"
        if meth == "copy_move":
            assert src is not None and not ((src >= 128) & (m >= 128)).any()


@test
def nonai_variations_of_same_original_get_distinct_methods():
    rows = [{"orig_path": f"o{i // 3}", "mask_path": f"m{i // 3}", "var_id": i % 3, "sample_id": f"s{i}"} for i in range(300)]
    a = nonai.assign_methods(rows)
    for g in range(100):
        ms = [a[f"s{3 * g + v}"] for v in range(3)]
        assert len(set(ms)) == 3, ms
    assert set(a.values()) == set(nonai.METHODS) and a == nonai.assign_methods(list(reversed(rows)))


@test
def nonai_method_assignment_is_deterministic_and_covers_all():
    ids = [f"tgif/training/cat/{i}_mask_segm.png_sd2-512_0.png" for i in range(400)]
    a = [nonai.choose_method(s) for s in ids]
    assert a == [nonai.choose_method(s) for s in ids] and set(a) == set(nonai.METHODS)


# ------------------------------------------------------------- loader
@test
def loader_label_alignment_survives_augmentation():
    with tempfile.TemporaryDirectory() as d:
        o = np.full((300, 400, 3), 40, np.uint8); m = box_mask(300, 400, 100, 200, 150, 300)
        e = o.copy(); e[m >= 128] = (250, 30, 30)
        Image.fromarray(e).save(os.path.join(d, "e.png")); Image.fromarray(m).save(os.path.join(d, "m.png"))
        row = {"image_path": "e.png", "mask_path": "m.png", "edit_kind": "ai_spliced", "image_class": "P",
               "sample_id": "x", "group_id": "g"}
        cfg = loader.LoaderConfig(tiles_per_image=4)
        cfg.aug.p_resize = cfg.aug.p_jpeg = cfg.aug.p_blur = 1.0
        n = 0
        for s in loader.TileSampler([row] * 6, d, cfg, seed=3).iter_epoch():
            t, lt = s["tile"].astype(int), s["labels"]
            red = (t[..., 0] > 180) & (t[..., 1] < 90)
            ai = lt == L.AI_GENERATED; au = lt == L.AUTHENTIC
            if ai.sum() > 200:
                assert red[ai].mean() > 0.9, red[ai].mean()
            if au.sum() > 200:
                assert red[au].mean() < 0.02, red[au].mean()
            assert s["cell_frac"].shape == (16, 16, 4) and np.allclose(s["cell_frac"].sum(-1)[s["cell_ignored"] < 1], 1, atol=1e-5)
            n += 1
        assert n == 24


# ------------------------------------------------------------- registry / shortcuts
@test
def registry_detects_split_leakage_and_overlap():
    rows = [{"group_id": "coco:1", "split": "training"}, {"group_id": "coco:1", "split": "testing"},
            {"group_id": "coco:2", "split": "training"}]
    assert registry.split_consistency(rows) == {"coco:1": ["testing", "training"]}
    ov = registry.cross_dataset_overlap(rows, {"cocoglide": {"coco:2", "coco:9"}})
    assert ov["cocoglide"]["training"] == 1
    kept, dropped = registry.exclude_groups(rows, {"coco:2"})
    assert dropped == 1 and all(r["group_id"] != "coco:2" for r in kept)


@test
def shortcut_detector_flags_size_shortcut():
    rows = [{"image_class": "P", "width": 512, "height": 512, "format": "PNG", "dataset": "t", "file_bytes": 1}] * 20 + \
           [{"image_class": "A", "width": 1024, "height": 768, "format": "PNG", "dataset": "t", "file_bytes": 1}] * 20
    rep = shortcuts.analyze(rows)
    assert rep["A_vs_P"]["width"] == 1.0 and "width" in rep["A_vs_P"]["flags"]
    assert rep["A_vs_P"]["format"] == 0.5


# ------------------------------------------------------------- metrics
@test
def metrics_thresholds_and_families():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2, 3], 200)
    P = np.eye(4)[y] * 0.7 + rng.dirichlet(np.ones(4), len(y)) * 0.3
    val = M.image_level(y, P)
    for f in (0.01, 0.05):
        t = val["thresholds_used"]["ai"][f"fpr{int(f*100)}"]
        neg = (P[:, 2] + P[:, 3])[~np.isin(y, (2, 3))]
        assert (neg >= t).mean() <= f + 1e-12
    assert val["macro_f1"] > 0.9 and val["ai"]["auc"] > 0.99
    test_ = M.image_level(y, P, thresholds=val["thresholds_used"])
    assert test_["thresholds_used"] == val["thresholds_used"]
    a = M.attribution([1] * 50 + [0] * 50, np.r_[rng.uniform(0.6, 1, 50), rng.uniform(0, 0.4, 50)])
    assert a["auc"] == 1.0 and a["misattribution_N_to_AI"] == 0.0
    lab = np.zeros((50, 50), np.uint8); lab[10:30, 10:30] = 2; lab[9, :] = 255
    prob = (lab == 2).astype(float); prob[9, :] = 1.0
    loc = M.localization(prob, lab)
    assert loc["f1"] == 1.0 and loc["iou"] == 1.0                     # ignore row not counted
    ci = M.cluster_bootstrap(lambda yy, ss: float(np.mean(yy == ss)), np.repeat(np.arange(40), 5),
                             np.ones(200), np.ones(200), B=200)
    assert ci["point"] == 1.0 and ci["n_groups"] == 40
    cal = M.calibration([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0]); assert cal["ece"] == 0 and cal["brier"] == 0


# ------------------------------------------------------------- v3: resumability
@test
def progress_resume_and_atomic_parts():
    with tempfile.TemporaryDirectory() as d:
        pr = progress.Progress(d)
        assert not pr.done("pair", ("training", "cat"))
        pr.complete("pair", ("training", "cat"), {"rows": [{"a": 1}], "rejects": [{"b": 2}]}, {"n": 1})
        pr2 = progress.Progress(d)                                    # "new session"
        assert pr2.done("pair", ("training", "cat")) and pr2.gather("pair", "rows") == [{"a": 1}]
        os.remove(pr2.part_path("pair", ("training", "cat"), "rejects"))
        assert not progress.Progress(d).done("pair", ("training", "cat"))   # missing output -> redo


# ------------------------------------------------------------- v3: reject diagnostics
def _textured(seed, h=240, w=320):
    r = np.random.default_rng(seed)
    return np.clip(photo(seed, h, w).astype(int) + r.integers(-40, 40, (h, w, 3)), 0, 255).astype(np.uint8)


def _regen_with_shift(o, m, gain=1.25, off=-30):
    e = np.clip(o.astype(np.float32) * gain + off, 0, 255)
    e[m >= 128] = _textured(77, *o.shape[:2])[m >= 128]
    return e.astype(np.uint8)


@test
def diagnostics_accept_global_shift_but_flag_mismatch():
    o = _textured(5)
    m = box_mask(y0=100, y1=130, x0=140, x1=180)                       # small edit, strong global shift
    e = _regen_with_shift(o, m)
    st, _ = tgif.change_stats(e, o, m)
    d, _ = rejects.diagnose(e, o, m, {})
    assert d["verdict"] == "accept_shift_corrected", d
    assert d["best_alt_auc"] > (st["diff_mask_auc"] or 0), (d, st)
    other = box_mask(y0=20, y1=60, x0=20, x1=60)                        # competitor that is NOT the edit
    d2, _ = rejects.diagnose(e, o, m, {"dog/x_mask_segm_512.png": other})
    assert d2["verdict"] == "accept_shift_corrected" and d2["candidates_auc"], d2
    d3, _ = rejects.diagnose(e, o, other, {"cat/true_mask.png": m})     # wrong intended mask
    assert d3["verdict"] == "possible_mismatch", d3
    bbox_same_object = box_mask(y0=90, y1=140, x0=130, x1=190)         # other mask TYPE of the same object
    d5, _ = rejects.diagnose(e, o, m, {"cat/x_mask_bbox.png": bbox_same_object})
    assert d5["verdict"] == "accept_shift_corrected" and d5["same_region_alternatives_auc"] and not d5["candidates_auc"], d5
    full = np.full_like(m, 255)                                         # competitor covering everything: no AUC
    d4, _ = rejects.diagnose(e, o, m, {"x/full.png": full})
    assert d4["verdict"] == "accept_shift_corrected" and d4["candidates_auc"] == {}, d4


@test
def build_unit_end_to_end_on_mini_tgif_tree():
    """Mini TGIF mirror: two categories share COCO id 42 (as in the TGIF training split)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "tgif")

        def save(folder, cat, name, arr):
            p = os.path.join(root, folder, "training", cat); os.makedirs(p, exist_ok=True)
            Image.fromarray(arr).save(os.path.join(p, name))
        o = _textured(3, 512, 512)
        m_cat = box_mask(512, 512, 200, 300, 200, 320); m_dog = box_mask(512, 512, 20, 90, 20, 120)
        for cat, m in (("cat", m_cat), ("dog", m_dog)):
            save("orig", cat, "42_orig_512.png", o); save("masks", cat, "42_mask_segm_512.png", m)
        fr = np.clip(o.astype(int) + 3, 0, 255).astype(np.uint8); fr[m_cat >= 128] = _textured(9, 512, 512)[m_cat >= 128]
        save("sd2-fr", "cat", "42_mask_segm.png_sd2-512_0.png", fr)
        save("sd2-fr", "cat", "42_mask_bbox.png_sd2-512_1.png", fr)       # no bbox mask -> pair_lookup reject
        rows, rej = tgif.build_unit(root, "training", "cat", os.path.join(d, "derived"),
                                    review_dir=os.path.join(d, "review"))
        P = [r for r in rows if r["image_class"] == "P"]; A = [r for r in rows if r["image_class"] == "A"]
        assert len(P) == 1 and len(A) == 1 and P[0]["mask_path"].endswith("cat/42_mask_segm_512.png"), (P, rej)
        assert P[0]["wrong_category_mask"].startswith("dog/") and P[0]["wrong_category_mask_auc"] < 0.65, P[0]
        assert len(rej) == 1 and rej[0]["reject_stage"] == "pair_lookup" and "mask" in rej[0]["reject_reason"], rej
        assert os.path.exists(os.path.join(d, P[0]["change_path"]))


# ------------------------------------------------------------- v3: non-AI builder
@test
def nonai_builder_one_per_original_mask_and_foreign_donor():
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for g in range(4):
            Image.fromarray(photo(20 + g)).save(os.path.join(d, f"o{g}.png"))
            Image.fromarray(box_mask()).save(os.path.join(d, f"m{g}.png"))
            for v in range(3):
                rows.append({"dataset": "tgif", "split": "training", "category": "c", "image_class": "P",
                             "variant": "sd2-fr", "orig_path": f"o{g}.png", "mask_path": f"m{g}.png",
                             "group_id": f"coco:{g}", "sample_id": f"s{g}_{v}", "coco_id": str(g), "mask_type": "segm"})
        n, f, t = nonai_build.build_nonai(rows, d, os.path.join(d, "out"), methods=["splice", "telea"])
        assert len(n) + len(f) == 4 and len({r["pixel_md5"] for r in n}) == len(n), (n, f)
        assert all(len(r["matched_to"]) == 3 for r in n)
        assert all(r["donor_group"] != r["group_id"] for r in n if r["method"] == "nonai:splice")


# ------------------------------------------------------------- v3: shortcut probe
@test
def probe_detects_encoding_shortcut():
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for i in range(40):
            im = photo(100 + i, 256, 256)
            p = f"{i}.jpg" if i % 2 else f"{i}.png"
            Image.fromarray(im).save(os.path.join(d, p), **({"quality": 40} if i % 2 else {}))
            rows.append({"image_path": p})
        y = np.array([i % 2 for i in range(40)]); g = np.arange(40)
        raw = probe.probe_auc(probe.feature_table(rows, d, "raw"), y, g)
        assert raw["probe_auc"] > 0.9 and raw["single_feature_auc"]["jpeg_grid"] > 0.9, raw


# ------------------------------------------------------------- v3: OpenSDI parsing / analysis
@test
def opensdi_key_parsing_and_analysis():
    k = opensdi.parse_key("partial/sd15/fake/002023686.jpg")
    assert k == {"type": "partial", "generator": "sd15", "cls": "fake", "num": 2023686, "ext": "jpg"}

    def meta(repo, key, label):
        return {"repo": repo, "key": key, "label": label, **opensdi.parse_key(key), "format": "JPEG",
                "width": 640, "height": 480, "file_bytes": 1000, "has_mask": False}
    rows = [meta("nebula/OpenSDI_train", f"entire/sd15/{c}/{n:012d}.jpg", int(c == "fake"))
            for c, n in [("fake", 1), ("real", 1), ("fake", 2), ("real", 3)]]
    rows.append(meta("nebula/OpenSDI_test", "entire/sd2/real/000000000003.jpg", 0))
    rep = opensdi.analyze(rows, {"tgif": {"coco:2"}})
    assert rep["fake_real_shared_ids"]["train|entire"] == 1
    assert rep["train_test_shared_ids"]["entire|real"] == 1
    assert rep["external_overlap"]["train|entire|fake"]["tgif"] == 1
    import json as _json
    _json.dumps(rep)                                                    # must be JSON-serialisable


@test
def opensdi_unverified_partial_cannot_be_labelled():
    try:
        L.pixel_label_map((10, 10), "unverified_partial", np.zeros((10, 10), np.uint8))
        raise AssertionError("unverified edit kind was accepted")
    except ValueError:
        pass


# ------------------------------------------------------------- v3: LaMa
@test
def lama_composite_and_audit_with_stub_model():
    class Stub(lama.LamaONNX):
        def __init__(self):
            self.out_scale = 1.0

        def _raw(self, img512, mask512):
            return np.full((512, 512, 3), 128, np.float32)
    o = photo(11, 700, 900); m = box_mask(700, 900, 300, 420, 400, 560)
    e, info = Stub().edit(o, m)
    alpha0 = nonai._alpha(m)[..., 0] == 0
    assert (e[alpha0] == o[alpha0]).all()
    assert (np.abs(e.astype(int) - o.astype(int)).max(2)[m >= 128] > 2).mean() > 0.5
    assert info["window"][2] == 512 and not info["lama_resample"]
    ok_row = {"sample_id": "x", "edit_family": "learned_inpainting", "image_class": "P", "edit_kind": "ai_spliced",
              "external_test_only": True, "split": "testing", "outside_identical_fraction": 1.0}
    assert lama.audit([ok_row])[0]
    ok, probs = lama.audit([dict(ok_row, split="training", outside_identical_fraction=0.9)])
    assert not ok and len(probs) == 2, probs


# ------------------------------------------------------------- v5: run-1 fixes and backups
@test
def opensdi_flat_keys_are_unstructured_not_misparsed():
    k = opensdi.parse_key("4085469.png")
    assert k["type"] == "unstructured" and k["cls"] == "unknown" and k["num"] == 4085469 and k["ext"] == "png"
    assert opensdi.group_of("unstructured", 5) == "opensdi_unstructured:5"
    rows = [{"repo": "nebula/OpenSDI_test", "key": f"{n}.png", "label": 1, **opensdi.parse_key(f"{n}.png")} for n in range(50)]
    rep = opensdi.analyze(rows, {})
    assert len(rep["counts"]) == 1, rep["counts"]                     # one bucket, not one per file


@test
def backup_snapshot_archive_verify_restore_and_checkpoints():
    from ai_detection_module.data import backup
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "reports"); os.makedirs(os.path.join(src, "sub"))
        open(os.path.join(src, "a.json"), "w").write('{"x": 1}')
        open(os.path.join(src, "sub", "b.jsonl"), "w").write('{"y": 2}\n')
        snaps = os.path.join(d, "snapshots")
        s1 = backup.snapshot(src, snaps, "reports")
        assert s1 and os.path.exists(os.path.join(s1, "sub", "b.jsonl"))
        assert backup.snapshot(src, snaps, "reports") is None          # unchanged -> no duplicate snapshot
        data = os.path.join(d, "derived", "nonai"); os.makedirs(data)
        for i in range(3):
            Image.fromarray(photo(i, 40, 50)).save(os.path.join(data, f"{i}.png"))
        arch = os.path.join(d, "drive_backups")
        man = backup.archive_dir(data, arch, "nonai")
        assert man["n_files"] == 3 and backup.verify_archive(arch, "nonai")["ok"]
        assert backup.archive_dir(data, arch, "nonai").get("skipped") == "unchanged"
        restored = os.path.join(d, "vm_after_reset")
        assert backup.restore_archive(arch, "nonai", restored) == 3
        assert backup.restore_archive(arch, "nonai", restored) == 0     # already present -> nothing rewritten
        ck = os.path.join(d, "model.pt"); ckdir = os.path.join(d, "ckpt")
        for e in range(4):
            open(ck, "wb").write(bytes([e]) * 100)
            backup.backup_checkpoint(ck, ckdir, keep=2, tag=f"epoch{e}")
        kept = sorted(f for f in os.listdir(ckdir) if f.endswith("model.pt"))
        assert kept == ["epoch2__model.pt", "epoch3__model.pt"], kept
        pr = progress.Progress(os.path.join(d, "work"))
        pr.complete("nonai", ("training",), {"rows": [{"a": 1}]})
        assert pr.done("nonai", ("training",)) and pr.forget("nonai", ("training",), "images lost")
        assert not progress.Progress(os.path.join(d, "work")).done("nonai", ("training",))   # survives reload
        st = backup.storage_status(os.path.join(d, "drive", "MyDrive", "x"), mount_point=os.path.join(d, "drive"), in_colab=True)
        assert not st["persistent"] and "NOT mounted" in st["kind"]


# ------------------------------------------------------------- v6: stores, class F, decisions
@test
def progress_resumes_from_moved_work_dir_and_old_absolute_paths():
    import json as _j, shutil as _sh
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a"); pr = progress.Progress(a)
        pr.complete("pair", ("training", "cat"), {"rows": [{"x": 1}]})
        b = os.path.join(d, "b"); _sh.copytree(a, b)                        # e.g. restored on a new VM
        assert progress.Progress(b).done("pair", ("training", "cat"))
        rec = {"unit": ["nonai", "training"], "files": ["/content/phase2_work/parts/nonai/rows/training.jsonl"], "info": {}}
        os.makedirs(os.path.join(b, "parts", "nonai", "rows"))
        open(os.path.join(b, "parts", "nonai", "rows", "training.jsonl"), "w").write("{}\n")
        open(os.path.join(b, "progress.jsonl"), "a").write(_j.dumps(rec) + "\n")
        assert progress.Progress(b).done("nonai", ("training",))           # run-1 style absolute path re-rooted


@test
def local_store_sync_restore_and_verified_upload():
    from ai_detection_module.data import remote
    with tempfile.TemporaryDirectory() as d:
        sink = remote.LocalSink(os.path.join(d, "store"))
        work = os.path.join(d, "vm", "run_x"); pr = progress.Progress(work)
        pr.complete("pair", ("testing", "elephant"), {"rows": [{"a": 1}]})
        s = remote.WorkSync(sink, work, "run_x", min_interval=0)
        s.now(); s.now()
        assert sink.exists("run_x/work_state.tar") and sink.exists("run_x/work_state.prev.tar")
        work2 = os.path.join(d, "vm2", "run_x")
        msg = remote.WorkSync(sink, work2, "run_x").restore()
        assert msg.startswith("restored") and progress.Progress(work2).done("pair", ("testing", "elephant")), msg
        assert remote.WorkSync(sink, os.path.join(d, "vm3", "other"), "other").restore().startswith("no saved state")
        f = os.path.join(d, "x.bin"); open(f, "wb").write(b"abc" * 1000)
        rec = remote.put_verified(sink, f, "run_x/datasets/x.bin")
        assert rec["verified"] and rec["algo"] == "sha256"


@test
def hf_store_checksum_logic_with_fake_api():
    from ai_detection_module.data import remote

    class Lfs(dict):
        pass

    class FakeApi:
        def __init__(self):
            self.files = {}

        def create_repo(self, *a, **k):
            pass

        def repo_info(self, *a, **k):
            return type("I", (), {"private": True})()

        def upload_file(self, path_or_fileobj, path_in_repo, **k):
            self.files[path_in_repo] = open(path_or_fileobj, "rb").read()

        def list_repo_files(self, *a, **k):
            return list(self.files)

        def get_paths_info(self, repo, paths, **k):
            import hashlib as _h
            out = []
            for p in paths:
                if p in self.files:
                    b = self.files[p]
                    lfs = Lfs(sha256=_h.sha256(b).hexdigest()) if len(b) > 100 else None
                    blob = _h.sha1(b"blob %d\0" % len(b) + b).hexdigest()
                    out.append(type("F", (), {"lfs": lfs, "blob_id": blob})())
            return out
    with tempfile.TemporaryDirectory() as d:
        sink = remote.HFSink("me/repo", api=FakeApi())
        big, small = os.path.join(d, "big.tar"), os.path.join(d, "s.json")
        open(big, "wb").write(os.urandom(5000)); open(small, "w").write("{}")
        assert remote.put_verified(sink, big, "r/datasets/big.tar")["algo"] == "sha256"
        rs = remote.put_verified(sink, small, "r/s.json")
        assert rs["algo"] == "git-blob-sha1" and rs["verified"]
        api = FakeApi(); api.repo_info = lambda *a, **k: type("I", (), {"private": False})()
        try:
            remote.HFSink("me/public", api=api); raise AssertionError("public repo accepted")
        except RuntimeError:
            pass


def _scene(seed, h=240, w=320):
    """Independent smooth random scenes (unlike photo()/_textured(), which share a layout)."""
    import cv2 as _cv
    r = np.random.default_rng(seed).uniform(0, 255, (h, w, 3)).astype(np.float32)
    return np.clip(_cv.GaussianBlur(r, (0, 0), 12) * 4 - 380, 0, 255).astype(np.uint8)


@test
def fclass_isolation_split_and_source_relation():
    idx = {"train_entire": {"fake": {"s1": [1, 2, 3, 4, 5]}, "real": {"s1": [1, 2, 3, 4, 6]}},
           "test_entire_ids": [2], "test_unstructured_nums": [3]}
    held = fclass.heldout_groups(idx, {"cocoglide_coco_ids": [4]}, {"testing": []})
    keep, excl = fclass.candidates(idx, held)
    assert [k["num"] for k in keep] == [1], (keep, excl)
    assert excl["fake_without_real"] == 1 and excl["heldout:opensdi_test_entire"] == 1 and excl["heldout:cocoglide"] == 1
    assert fclass.split_of("coco:1") == fclass.split_of("coco:1")
    sp = collections.Counter(fclass.split_of(f"coco:{i}") for i in range(4000))
    assert 0.66 < sp["training"] / 4000 < 0.74 and sp["testing_candidate"] > 450, sp
    real = _scene(1)
    assert fclass.verify_pair(_scene(2, 200, 260), real)["fake_unrelated_to_source"]
    img2img = np.clip(real.astype(int) + 12, 0, 255).astype(np.uint8)
    assert not fclass.verify_pair(img2img, real)["fake_unrelated_to_source"]


@test
def fclass_fetch_with_stub_shards_records_rejects():
    import io as _io
    def jpg(a):
        b = _io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=90); return b.getvalue()
    real1, real2 = _scene(1), _scene(3)
    rows_in = [{"key": "entire/sd15/fake/000000000001.jpg", "image": {"bytes": jpg(_scene(2))}},
               {"key": "entire/sd15/real/000000000001.jpg", "image": {"bytes": jpg(real1)}},
               {"key": "entire/sd15/fake/000000000007.jpg", "image": {"bytes": jpg(real2)}},     # 'fake' = its own photo
               {"key": "entire/sd15/real/000000000007.jpg", "image": {"bytes": jpg(real2)}}]
    orig = opensdi.iter_row_groups
    opensdi.iter_row_groups = lambda *a, **k: iter([rows_in])
    try:
        with tempfile.TemporaryDirectory() as d:
            sel = [{"num": 1, "group_id": "coco:1", "fake_shard": "s", "real_shard": "s", "split": "training"},
                   {"num": 7, "group_id": "coco:7", "fake_shard": "s", "real_shard": "s", "split": "testing_candidate"},
                   {"num": 9, "group_id": "coco:9", "fake_shard": "s", "real_shard": "s", "split": "training"}]
            rows, rej = fclass.fetch(sel, "repo", os.path.join(d, "f"), d, log=lambda *a: None)
            assert {(r["image_class"], r["group_id"]) for r in rows} == {("F", "coco:1"), ("A", "coco:1")}
            assert {r["stage"] for r in rej} == {"source_relation", "fetch"}, rej
            assert all(len(r["sha256"]) == 64 and os.path.exists(os.path.join(d, r["image_path"])) for r in rows)
    finally:
        opensdi.iter_row_groups = orig


@test
def decisions_guard_comparison_and_fallback_set():
    from ai_detection_module.data import policy
    rows = [{"dataset": "tgif", "split": "training", "image_class": "P", "validation_path": "shift_corrected", "sample_id": "a"},
            {"dataset": "tgif", "split": "testing", "image_class": "P", "validation_path": "primary", "sample_id": "t1"},
            {"dataset": "tgif", "split": "testing", "image_class": "N", "sample_id": "n__fallback"},
            {"dataset": "tgif", "split": "testing", "image_class": "P", "sample_id": "new"},
            {"dataset": "tgif", "split": "testing", "image_class": "P", "edit_family": "learned_inpainting", "sample_id": "l"}]
    before = [(r["image_class"], r["split"]) for r in rows]
    c = policy.apply_decisions(rows)
    assert c == {"D1_shift_corrected_pixel_excluded": 1, "lama_excluded": 1}
    assert rows[0]["pixel_eval"] is False and rows[0]["image_eval"] is True
    assert [(r["image_class"], r["split"]) for r in rows] == before                  # labels/splits untouched
    g = policy.frozen_test_guard(rows, {"sample_ids": ["t1", "gone"]})
    assert g["missing"] == 1 and g["extra_d2_fallback_rows"] == 1 and g["extra_other"] == 1 and not g["ok"]
    assert rows[3]["not_in_frozen_test"] and rows[3]["image_eval"] is False
    ref = {"rows": [{"sample_id": "t1", "pixel_md5": "x", "image_class": "P", "validation_path": "primary"}],
           "rejects": [{"sample_id": "r1"}], "nonai_failures": [{"pair": "o|m"}]}
    same = policy.compare_to_run1([dict(rows[1], pixel_md5="x")], [{"sample_id": "r1"}], [{"pair": "o|m"}], ref)
    assert same["identical"], same
    diff = policy.compare_to_run1([dict(rows[1], pixel_md5="y")], [], [], ref)
    assert not diff["identical"] and diff["pixel_md5_differs"] == 1
    with tempfile.TemporaryDirectory() as d:
        o = photo(5); m = box_mask(y0=20, y1=230, x0=20, x1=300)
        os.makedirs(os.path.join(d, "s")); Image.fromarray(o).save(os.path.join(d, "s", "o.png"))
        Image.fromarray(m).save(os.path.join(d, "s", "m.png")); Image.fromarray(photo(6)).save(os.path.join(d, "s", "o2.png"))
        P = [{"dataset": "tgif", "split": "testing", "image_class": "P", "orig_path": "s/o.png", "mask_path": "s/m.png",
              "group_id": "coco:1", "sample_id": "p1", "category": "c", "variant": "sd2-sp"},
             {"dataset": "tgif", "split": "testing", "image_class": "P", "orig_path": "s/o2.png", "mask_path": "s/m.png",
              "group_id": "coco:2", "sample_id": "p2", "category": "c", "variant": "sd2-sp"}]
        fail = {"pair": "s/o.png|s/m.png", "method": "copy_move", "reason": "mask too large", "split": "testing", "matched_to": ["p1"]}
        keep = dict(fail)
        fb, ff = policy.build_nonai_fallback([fail], P, d, os.path.join(d, "der"))
        assert fail == keep and len(fb) == 1 and not ff
        r = fb[0]
        assert r["method_fallback_from"] == "copy_move" and r["method"] != "nonai:copy_move" and r["sample_id"].endswith("__fallback")
        assert "fallback" in r["image_path"] and r["fallback_for_failure"] == keep


@test
def probe_matched_policy_removes_size():
    rng = np.random.default_rng(0)
    a = probe.matched(photo(1, 300, 500), rng); b = probe.matched(photo(2, 700, 400), rng)
    assert a.shape == b.shape == (512, 512, 3)


def main():
    for name, st, msg in RESULTS:
        print(f"[{st}] {name}" + (f"\n{msg}" if msg else ""))
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
