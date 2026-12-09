"""Cells of the AAWF-F1 Colab CPU notebook (used by build_f1.py). '@@PKG@@' is replaced by the package version."""

INTRO = r"""
# AAWF-F1: first AI-aware attack-adaptive weighted fusion pilot, **exploratory, CPU**
Approved 2026-11-26 (design v2 + final corrections). **CPU runtime.** No image generation, no training of large models, no change to the F2 gate (0.65), splits, labels or evidence.

* Reads `phase2_store/run3_validation/`, `run2_clean/` and the frozen `r3d9_aligned/` **read-only** (copied to the VM, checksum-verified). Writes **only** to `phase2_store/aawf_fusion_p1/`.
* Order (enforced): config → R3-D9 freeze check → features (119 training photos) → **calibration, condition estimator, reliability, recipe re-selection, weights, thresholds, criteria A1–A8 and the verdict by source-grouped nested CV on the training photos only** → **write-once freeze** → validation (28 photos: **exploratory second look**) → FLUX (exploratory) → TGIF SD2 (exploratory illustration) → report.
* **Global AI-generation detection only: no partial-edit claim.** Main comparison: adaptive fusion (M6) vs optimised fixed fusion (M5). Package `@@PKG@@`.
"""

DEPS = r"""
import importlib, platform, shutil, sys, os
REQUIRED = ["numpy", "cv2", "PIL", "sklearn", "scipy", "torch", "transformers", "psutil", "requests"]
_missing = []
for _m in REQUIRED:
    try:
        importlib.import_module(_m)
    except Exception as _e:
        _missing.append(f"{_m}: {_e}")
assert not _missing, f"missing dependencies: {_missing}"
import psutil
DEP_VERSIONS = {"python": platform.python_version(), **{m: getattr(importlib.import_module(m), "__version__", "?") for m in REQUIRED}}
print("dependencies OK (no pip installs):", DEP_VERSIONS)
print(f"RAM {psutil.virtual_memory().total/1e9:.1f} GB | disk free {shutil.disk_usage('/content' if os.path.isdir('/content') else '.').free/1e9:.1f} GB")
"""

SETUP = r"""
import os, json, glob, zipfile, hashlib, subprocess, time, tarfile
IN_COLAB = os.path.isdir("/content")
BASE = "/content" if IN_COLAB else os.path.abspath("colab_sim")
PACKAGE_VERSION = "@@PKG@@"
LAPTOP_DRYRUN = False          # laptop only: pseudo-validation from training photos + fake feature models; refused on Colab
if IN_COLAB:
    assert LAPTOP_DRYRUN is False, "pre-registered settings must not be changed on Colab"
    from google.colab import drive
    drive.mount("/content/drive")
STORE_ROOT = "/content/drive/MyDrive/AAWF/phase2_store" if IN_COLAB else os.path.abspath("colab_sim/phase2_store")
RUN3, RUN2, R3D9_STORE = f"{STORE_ROOT}/run3_validation", f"{STORE_ROOT}/run2_clean", f"{STORE_ROOT}/r3d9_aligned"
DEST = f"{STORE_ROOT}/aawf_fusion_p1"          # the ONLY Drive folder this notebook writes
OUT, INP, RAW, CODE_DIR = f"{BASE}/f1_out", f"{BASE}/f1_inputs", f"{BASE}/f1_raw", f"{BASE}/f1_code"
for d in (OUT, INP, RAW):
    os.makedirs(d, exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
PKG = None
for p in sorted(glob.glob(f"{BASE}/aawf_f1_package*.zip"), key=os.path.getmtime, reverse=True) + \
         sorted(glob.glob(f"{BASE}/drive/MyDrive/AAWF/aawf_f1_package*.zip"), key=os.path.getmtime, reverse=True):
    try:
        if json.loads(zipfile.ZipFile(p).read("F1_PACKAGE_INFO.json")).get("package_version") == PACKAGE_VERSION:
            PKG = p; break
    except Exception:
        pass
assert PKG, f"no {PACKAGE_VERSION} package found: upload aawf_f1_package.zip to My Drive/AAWF"
PKG_SHA = sha(PKG); INFO = json.loads(zipfile.ZipFile(PKG).read("F1_PACKAGE_INFO.json"))
shutil.rmtree(CODE_DIR, ignore_errors=True); zipfile.ZipFile(PKG).extractall(CODE_DIR)
_bad = [f for f, h in INFO["files"].items() if sha(os.path.join(CODE_DIR, f)) != h]
assert not _bad, f"package files do not match their checksums: {_bad}"
sys.path.insert(0, CODE_DIR)
for k in [k for k in sys.modules if k.startswith(("ai_detection_module", "aawf_r3d8", "aawf_r3d9", "aawf_f1"))]:
    del sys.modules[k]
for suite, n in INFO["expected_tests"].items():
    r = subprocess.run([sys.executable, "-m", suite], cwd=CODE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(suite, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    assert r.returncode == 0 and f"{n}/{n} passed" in r.stdout, f"{suite}: expected {n}/{n} tests to pass"
from aawf_f1 import core as F, fusion as FU, evaluate as EV, runner as RN
from aawf_r3d9 import core as K
from aawf_r3d8 import mitigation as M8
from ai_detection_module.data import progress, tgif_fetch, fgen_checks
assert open(f"{CODE_DIR}/aawf_f1/resources/config.json", encoding="utf-8").read() == F.config_json(), "config resource != code"
print("package", PKG, "| sha256", PKG_SHA, "| config sha256", F.config_sha256())
def _guard(path):
    a = os.path.abspath(path)
    assert a == os.path.abspath(DEST) or a.startswith(os.path.abspath(DEST) + os.sep), f"write outside aawf_fusion_p1 refused: {a}"
    for ro in (RUN3, RUN2, R3D9_STORE, f"{STORE_ROOT}/r3d8_mitigation", f"{STORE_ROOT}/r3d10a_lowlevel"):
        assert not a.startswith(os.path.abspath(ro)), f"write into a read-only folder refused: {a}"
def sync_out(label=""):
    n = 0
    for p in glob.glob(f"{OUT}/**/*", recursive=True):
        if not os.path.isfile(p) or ".tmp" in os.path.basename(p):
            continue
        q = os.path.join(DEST, os.path.relpath(p, OUT)); _guard(q)
        if os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p) and sha(q) == sha(p):
            continue
        os.makedirs(os.path.dirname(q), exist_ok=True); shutil.copy2(p, q + ".tmp"); os.replace(q + ".tmp", q)
        assert sha(q) == sha(p), f"Drive copy differs: {q}"
        n += 1
    return n
if os.path.isdir(DEST):
    _r = 0
    for q in glob.glob(f"{DEST}/**/*", recursive=True):
        p = os.path.join(OUT, os.path.relpath(q, DEST))
        if os.path.isfile(q) and ".tmp" not in os.path.basename(q) and not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy2(q, p); _r += 1
    print("resumed from Drive:", _r, "files")
print("writes only to:", DEST)
"""

INPUTS = r"""
INPUTS = json.load(open(f"{CODE_DIR}/aawf_f1/resources/inputs.json"))
for src_root, k in ((RUN3, "run3_validation"), (RUN2, "run2_clean"), (R3D9_STORE, "r3d9_aligned")):
    for rel, want in INPUTS[k].items():
        dst = f"{INP}/{k}/{rel}"
        if not (os.path.exists(dst) and sha(dst) == want):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f"{src_root}/{rel}", dst)
        assert sha(dst) == want, f"{k}/{rel}: checksum differs from the verified laptop record - STOP and send me this"
print("inputs verified:", {k: len(INPUTS[k]) for k in ("run3_validation", "run2_clean", "r3d9_aligned")})
R3D9 = f"{INP}/r3d9_aligned"
FZ9, REC9 = RN.verify_r3d9(R3D9, OUT)
print("R3-D9 freeze verified:", REC9["freeze_sha256"][:16], "| frozen models", REC9["models_verified"])
with tarfile.open(f"{INP}/run3_validation/work_state_gpu.tar") as t:
    G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith("manifests/")}
MAN = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
VAE = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
PHOTOS = K.photos_from_manifests(MAN, VAE)
S_ph, C_ph, X_ph = K.partition(PHOTOS)
assert (len(S_ph), len(C_ph), len(X_ph)) == (119, 28, 55), (len(S_ph), len(C_ph), len(X_ph))
need = {r["image_path"] for r in MAN} | {p["V"] for p in PHOTOS}
arch = {"f2_pilot_sources": "f2_sources", **{f"f2_pilot_{g}": f"f2/{g}" for g in K.TRAIN_GENS + [K.HELDOUT]},
        **{f"f2_vae_{g}": f"f2_vae_control/{g}" for g in K.TRAIN_GENS + [K.HELDOUT]}}
for name, rel in arch.items():
    with tarfile.open(f"{INP}/run3_validation/datasets/{name}.tar") as t:
        for m in t:
            p = f"{rel}/{m.name}"
            if m.isfile() and p in need and not os.path.exists(f"{RAW}/{p}"):
                o = os.path.abspath(f"{RAW}/{p}"); assert o.startswith(os.path.abspath(RAW) + os.sep)
                os.makedirs(os.path.dirname(o), exist_ok=True)
                with t.extractfile(m) as s_, open(o, "wb") as d_:
                    d_.write(s_.read())
miss = [p for p in need if not os.path.exists(f"{RAW}/{p}")]
assert not miss, f"{len(miss)} images missing after extraction, e.g. {miss[:3]}"
if LAPTOP_DRYRUN:                       # laptop only: never touch real validation / FLUX images
    _pS, _pC = [], []
    for _g in K.TRAIN_GENS:
        _gp = [p for p in S_ph if p["gen"] == _g]; _pS += _gp[:10]; _pC += [dict(p, split="validation") for p in _gp[10:14]]
    S_ph, C_ph = _pS, _pC
    X_ph = []
print("photos S/C/X:", len(S_ph), len(C_ph), len(X_ph), "| by generator (S):", {g: sum(p["gen"] == g for p in S_ph) for g in K.TRAIN_GENS})
print("conditions: K_train", F.K_TRAIN, "| K_unk", F.K_UNK)
"""

CONFIG = r"""
CFG_SHA = RN.write_config(OUT); sync_out("config"); print("config sha256:", CFG_SHA)
"""

FEATURES = r"""
import numpy as np
if LAPTOP_DRYRUN:
    class _Fake:
        def __init__(self, d): self.d = d
        def images(self, rgbs, native=False):
            import cv2
            v = np.stack([cv2.resize(r, (8, 8)).reshape(-1)[: self.d].astype(float) + 1 for r in rgbs]); return v / np.linalg.norm(v, axis=1, keepdims=True)
    MODELS = {"clip": _Fake(48), "dino": _Fake(64)}
    def DRY_FROZEN(s_):                 # laptop dry run only: stand-in frozen models with the fake feature dimensions (real path: smoke test)
        mods, rec = RN.frozen_models(R3D9, FZ9, s_)
        dim = {"clip": 48, "dino": 64}
        return {d_: {"mean": np.zeros(dim[F.DETECTORS[d_][1]]), "scale": np.ones(dim[F.DETECTORS[d_][1]]),
                     "coef": np.random.default_rng(7).normal(size=dim[F.DETECTORS[d_][1]]), "intercept": np.zeros(1)} for d_ in mods}, rec
else:
    DRY_FROZEN = None
    MODELS = {"clip": fgen_checks.Clip(*K.CLIP_MODEL, device="cpu", cache_dir=f"{BASE}/hf_cache"), "dino": K.Dino(cache_dir=f"{BASE}/hf_cache")}
t0 = time.time()
RN.compute_features(OUT, "S", S_ph, RAW, MODELS, log=lambda m: (print(m), sync_out("features S")))
sync_out("features S"); print("S features ready", round((time.time() - t0) / 60, 1), "min")
"""

NESTED = r"""
t0 = time.time()
FZ, SR = RN.selection(OUT, S_ph, FZ9); sync_out("freeze")
V = SR["combined"]
print("FROZEN. freeze sha256:", open(f"{OUT}/freeze.sha256").read(), f"({round((time.time() - t0) / 60, 1)} min)")
print("VERDICT (training photos, nested out-of-fold):", V["verdict"], "| failed:", V["failed"])
print("primary improvements:", V["primary_improvements"], "| Holm:", {k: (round(v["p_holm"], 4), v["reject"]) for k, v in V["hypotheses"]["holm"].items()})
for n_ in V["notes"]:
    print("  note:", n_)
for s, r in SR["seeds"].items():
    mm = r["metrics"]["methods"]
    print(f"  seed {s}: " + " | ".join(f"{m} AUC {mm[m]['K_train']['auc']} wFPR {mm[m]['K_train']['wfpr']} TPR {mm[m]['K_train']['tpr']}" for m in ("BEST", "M5", "M6")))
"""

SECOND = r"""
RN.compute_features(OUT, "C", C_ph, RAW, MODELS, log=lambda m: (print(m), sync_out("features C")))
CR = RN.evaluate_set(OUT, "C", C_ph, R3D9, FZ9, "EXPLORATORY SECOND LOOK: photos previously evaluated in R3-D9", models_fn=DRY_FROZEN); sync_out("second look")
for s, r in CR["seeds"].items():
    print(f"  seed {s}: direction vs S:", {k: v["same_direction"] for k, v in r["direction_vs_S"].items()})
"""

FLUX = r"""
if X_ph:
    RN.compute_features(OUT, "X", X_ph, RAW, MODELS, log=lambda m: (print(m), sync_out("features X")))
    XR = RN.evaluate_set(OUT, "X", X_ph, R3D9, FZ9, "EXPLORATORY (FLUX, unseen generator)", models_fn=DRY_FROZEN); sync_out("flux")
"""

TGIF = r"""
try:
    r2 = f"{INP}/run2_state"
    if not os.path.isdir(r2):
        with tarfile.open(f"{INP}/run2_clean/work_state.tar") as t:
            for m in t:
                o = os.path.abspath(os.path.join(r2, m.name))
                if m.isfile() and o.startswith(os.path.abspath(r2) + os.sep):
                    os.makedirs(os.path.dirname(o), exist_ok=True)
                    with t.extractfile(m) as s_, open(o, "wb") as d_:
                        d_.write(s_.read())
    PAIR = progress.Progress(r2).gather("pair", "rows")
    FROZEN = set(json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/frozen_test_split.json"))["group_ids"])
    E_rows = []
    for v in ("sd2-sp", "sd2-fr"):                       # sdxl-fr and ps-sp are reserved: never selected
        best = {}
        for r in sorted([r for r in PAIR if r.get("image_class") == "P" and r.get("split") == "training" and r.get("variant") == v
                         and r["group_id"] not in FROZEN], key=lambda r: hashlib.sha256(("r3d9|tgif|" + r["sample_id"]).encode()).hexdigest()):
            best.setdefault(r["group_id"], r)
        E_rows += list(best.values())[:40]
    assert not any(r["variant"] in ("sdxl-fr", "ps-sp") for r in E_rows)
    TG = f"{RAW}/tgif"
    def _have(r): return os.path.exists(f"{RAW}/{r['image_path']}") and os.path.exists(f"{RAW}/{r['orig_path']}")
    if not all(_have(r) for r in E_rows):
        for v in ("sd2-sp", "sd2-fr"):
            rows = [r for r in E_rows if r["variant"] == v]
            tgif_fetch.fetch(TG, v, "training", categories=sorted({r["image_path"].split("/")[3] for r in rows}), photo_ids=sorted({int(r["coco_id"]) for r in rows}), progress=False)
        tgif_fetch.fetch(TG, "orig", "training", categories=sorted({r["orig_path"].split("/")[3] for r in E_rows}), photo_ids=sorted({int(r["coco_id"]) for r in E_rows}), progress=False)
    E_rows = [r for r in E_rows if _have(r)]
    E_ph = [{"group": r["group_id"], "variant": r["variant"], "mask_area": float(r["mask_area"]), "A": r["orig_path"], "F": r["image_path"], "split": "training"} for r in E_rows]
    RN.compute_features(OUT, "E", E_ph, RAW, MODELS, image_loader=lambda p, raw: {"A": K.load(raw, p["A"]), "F": K.load(raw, p["F"])})
    ER = RN.evaluate_E(OUT, E_ph, R3D9, FZ9, models_fn=DRY_FROZEN); sync_out("tgif")
    print("TGIF photos:", ER["by_variant"], "| M6 AUC by variant (first seed):", {v: x["M6"]["auc"] for v, x in list(ER["seeds"].values())[0].items()})
except Exception as e:
    print("TGIF exploratory module FAILED (recorded; primary results unaffected):", type(e).__name__, str(e)[:300])
    RN._w(f"{OUT}/E_failed.json", {"error": f"{type(e).__name__}: {e}"}); sync_out("tgif failed")
"""

REPORT = r"""
REP = RN.report(OUT, extra={"versions": {**DEP_VERSIONS, **M8.versions()}, "package": {"path": PKG, "sha256": PKG_SHA, "version": PACKAGE_VERSION},
                            "inputs_verified": INPUTS, "laptop_dryrun": LAPTOP_DRYRUN})
sync_out("report")
bad = [os.path.relpath(p, OUT) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and ".tmp" not in os.path.basename(p)
       and not (os.path.exists(os.path.join(DEST, os.path.relpath(p, OUT))) and sha(os.path.join(DEST, os.path.relpath(p, OUT))) == sha(p))]
print(open(f"{OUT}/AAWF_F1_REPORT.md", encoding="utf-8").read()[:6000])
print("\nfiles on Drive not matching the VM copy:", bad)
print("\nAAWF-F1 PILOT COMPLETE: download My Drive/AAWF/phase2_store/aawf_fusion_p1 and send it to me." if not bad else "\nNOT COMPLETE: run this cell again.")
"""


def cells(pkg):
    md = lambda s: ("markdown", s.replace("@@PKG@@", pkg))
    code = lambda s: ("code", s.replace("@@PKG@@", pkg))
    return [md(INTRO), md("## 0. Runtime and dependencies"), code(DEPS),
            md("## S. Drive, package, tests, write guard"), code(SETUP),
            md("## I. Inputs (read-only copies, checksum-verified), frozen R3-D9 detectors, partitions"), code(INPUTS),
            md("## P. Pre-registered configuration (criteria, hypotheses, verdict rules; written before any result)"), code(CONFIG),
            md("## F. Feature models (pinned) and training-photo features: 18 conditions x 3 seeds x 2 views (resumable per condition)"), code(FEATURES),
            md("## N. Nested source-grouped procedure on the training photos only -> criteria A1-A8, Holm, verdict -> **write-once freeze**"), code(NESTED),
            md("## C. Validation photos: **exploratory second look** (previously evaluated in R3-D9; never used to tune; never confirmation)"), code(SECOND),
            md("## X. FLUX (exploratory only)"), code(FLUX),
            md("## E. TGIF SD2 (exploratory global-score illustration; **no partial-edit detection claim**; a failure here does not affect the primary results)"), code(TGIF),
            md("## R. Report and completion check"), code(REPORT)]
