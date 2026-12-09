"""Cells of the R3-D10-b v2 (erratum R3-D10b-E1) Colab **T4** notebook (used by build_r3d10b.py; v1 cells: archive_v1/colab_cells_v1.py). '@@PKG@@' = package version."""
import os as _os

_F1 = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "aawf_f1", "colab_cells.py"), encoding="utf-8").read()
_ns = {}
exec(compile(_F1, "f1cells", "exec"), _ns)

INTRO = r"""
# R3-D10-b v2: AEROBLADE-style reconstruction distance (SUPPORTING investigation), **T4 GPU**
Approved 2026-11-26 (design sec. 10 frozen; config v1 `cbdceb60...`), **pre-execution erratum R3-D10b-E1 approved 2026-11-27** (config v2 `8e0b448a...`): primary training operating point alpha **0.05** (alpha 0.10 kept as a diagnostic), B1 evaluation FPR limit unchanged at 0.10, C / X thresholds fixed from the training photos. See `docs/PHASE2_R3D10B_ERRATUM_E1.md`. Output folder: `phase2_store/r3d10b_aeroblade_v2`. **Runtime: T4 GPU.** Reconstructions exist only in memory; no persistent dataset images; no change to the F2 gate (0.65), splits or evidence. **Not integrated into AAWF-F2.**

* Gated decoders (SD3.5-medium, FLUX.1-schnell): accept their licences on Hugging Face with your account, then add **`HF_TOKEN`** in Colab **Secrets** (key icon), enable notebook access. The token is read with `userdata.get` and never printed or written.
* Order: config -> **real decoder + LPIPS checks (must pass; nothing is scored otherwise)** -> S scoring (3 training decoders, resumable per decoder and photo) -> analysis, criteria B1-B3, B5 -> **write-once freeze** -> C (second look) -> X (FLUX; FLUX decoder held out) -> report.
* Cross-decoder scoring (own decoder excluded, same bank for both classes) is the primary evidence; deployable full-bank scoring is known-decoder-family evidence. **Equal blur is a processing control, not proof of smoothness independence.** Package `@@PKG@@`.
"""

DEPS = r"""
import subprocess, sys, importlib, platform, os, shutil
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips==0.1.4"], check=True)       # pinned; the only install
REQUIRED = ["numpy", "cv2", "PIL", "sklearn", "scipy", "torch", "transformers", "diffusers", "lpips", "psutil", "huggingface_hub"]
_missing = []
for _m in REQUIRED:
    try:
        importlib.import_module(_m)
    except Exception as _e:
        _missing.append(f"{_m}: {_e}")
assert not _missing, f"missing dependencies: {_missing}"
import torch, psutil
DEP_VERSIONS = {"python": platform.python_version(), **{m: getattr(importlib.import_module(m), "__version__", "?") for m in REQUIRED}}
print("dependencies OK:", DEP_VERSIONS)
GPU = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if GPU else "NONE", "| RAM GB", round(psutil.virtual_memory().total / 1e9, 1))
"""

SETUP = _ns["SETUP"]
for a, b in ((_ns["SETUP"][_ns["SETUP"].index('DEST = f"{STORE_ROOT}/aawf_fusion_p1"'):].split("\n")[0], 'DEST = f"{STORE_ROOT}/r3d10b_aeroblade_v2"          # the ONLY Drive folder this notebook writes'),
             ('f"{BASE}/f1_out", f"{BASE}/f1_inputs", f"{BASE}/f1_raw", f"{BASE}/f1_code"', 'f"{BASE}/r10b_out", f"{BASE}/r10b_inputs", f"{BASE}/r10b_raw", f"{BASE}/r10b_code"'),
             ("aawf_f1_package", "aawf_r3d10b_v2_package"), ("F1_PACKAGE_INFO.json", "R3D10B_PACKAGE_INFO.json"),
             ('"aawf_r3d9", "aawf_f1"))', '"aawf_r3d9", "aawf_f1", "aawf_r3d10b"))'),
             ("from aawf_f1 import core as F, fusion as FU, evaluate as EV, runner as RN", "from aawf_f1 import runner as RN1\nfrom aawf_r3d10b import core as D, recon as RC, runner as RN"),
             ('assert open(f"{CODE_DIR}/aawf_f1/resources/config.json", encoding="utf-8").read() == F.config_json(), "config resource != code"',
              'assert D.config_sha256() == D.CONFIG_SHA256, "frozen config mismatch"'),
             ('"| config sha256", F.config_sha256()', '"| config sha256", D.config_sha256()'),
             ("write outside aawf_fusion_p1 refused", "write outside r3d10b_aeroblade_v2 refused"),
             ('RUN3, RUN2, R3D9_STORE = f"{STORE_ROOT}/run3_validation", f"{STORE_ROOT}/run2_clean", f"{STORE_ROOT}/r3d9_aligned"',
              'RUN3, RUN2, R3D9_STORE, F1_STORE = f"{STORE_ROOT}/run3_validation", f"{STORE_ROOT}/run2_clean", f"{STORE_ROOT}/r3d9_aligned", f"{STORE_ROOT}/aawf_fusion_p1"'),
             ('f"{STORE_ROOT}/r3d8_mitigation", f"{STORE_ROOT}/r3d10a_lowlevel")', 'f"{STORE_ROOT}/r3d8_mitigation", f"{STORE_ROOT}/r3d10a_lowlevel", F1_STORE, f"{STORE_ROOT}/aawf_fusion_p2", f"{STORE_ROOT}/r3d10b_aeroblade")')):
    assert a in SETUP, a
    SETUP = SETUP.replace(a, b)
# v2: read-only check by path component (a plain prefix test would treat r3d10b_aeroblade_v2 as inside the read-only v1 folder r3d10b_aeroblade)
_g = '        assert not a.startswith(os.path.abspath(ro)), f"write into a read-only folder refused: {a}"'
assert SETUP.count(_g) == 1, "guard line not found"
SETUP = SETUP.replace(_g, '        assert not (a == os.path.abspath(ro) or a.startswith(os.path.abspath(ro) + os.sep)), f"write into a read-only folder refused: {a}"')

INPUTS = r"""
INPUTS = json.load(open(f"{CODE_DIR}/aawf_r3d10b/resources/inputs.json"))
if LAPTOP_DRYRUN:
    INPUTS["aawf_fusion_p1"] = json.load(open(DRY_F1_INPUTS))
for src_root, k in ((RUN3, "run3_validation"), (RUN2, "run2_clean"), (F1_STORE, "aawf_fusion_p1")):
    for rel, want in INPUTS[k].items():
        dst = f"{INP}/{k}/{rel}"
        if not (os.path.exists(dst) and sha(dst) == want):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f"{src_root}/{rel}", dst)
        assert sha(dst) == want, f"{k}/{rel}: checksum differs from the verified record - STOP and send me this"
print("inputs verified:", {k: len(INPUTS[k]) for k in ("run3_validation", "run2_clean", "aawf_fusion_p1")})
with tarfile.open(f"{INP}/run3_validation/work_state_gpu.tar") as t:
    G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith("manifests/")}
MAN = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
VAE = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
PHOTOS = K.photos_from_manifests(MAN, VAE)
S_ph, C_ph, X_ph = K.partition(PHOTOS)
assert (len(S_ph), len(C_ph), len(X_ph)) == (119, 28, 55), (len(S_ph), len(C_ph), len(X_ph))
need = set()
for p in S_ph + C_ph + X_ph:
    need |= {p["A"], p["F"], p["V"], p["F"][: -len("__e1.jpg")] + "__native.png"}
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
if LAPTOP_DRYRUN:
    _pS, _pC = [], []
    for _g in K.TRAIN_GENS:
        _gp = [p for p in S_ph if p["gen"] == _g]; _pS += _gp[:10]; _pC += [dict(p, split="validation") for p in _gp[10:14]]
    S_ph, C_ph, X_ph = _pS, _pC, []
import numpy as np
_f1 = np.load(f"{INP}/aawf_fusion_p1/S/pred_s0.npz"); _af = _f1["part"] == "AF"
F1_PRED = {"pos": _f1["pos"][_af], "cond": _f1["cond"][_af], "y": _f1["y"][_af], "M1": _f1["pred|M1"][_af], "M2": _f1["pred|M2"][_af]}
print("photos S/C/X:", len(S_ph), len(C_ph), len(X_ph), "| AAWF-F1 out-of-fold CLIP/DINOv2 rows for comparison:", len(F1_PRED["y"]))
"""

CONFIG = r"""
CFG_SHA = RN.write_config(OUT); sync_out("config"); print("config sha256:", CFG_SHA, "(v2 = erratum E1 8e0b448a...; original v1 cbdceb60... preserved) | primary alpha", D.ALPHA, "| diagnostic alpha", D.ALPHA_DIAG)
"""

MODELS = r"""
DEVICE = "cuda" if GPU else "cpu"
if LAPTOP_DRYRUN:                                     # laptop: SIMULATED stand-ins, never results
    GET_AE = lambda name: RC.StandInAE({"sdxl_vae": 0.5, "pixart_sigma_vae": 0.8, "sd35_medium_vae": 1.1, "flux1_vae": 0.7}[name])
    DIST = RC.stand_in_distance
    print("LAPTOP DRY RUN: stand-in decoders (NOT VAEs)")
else:
    assert GPU, "R3-D10-b needs a T4 GPU runtime (Runtime -> Change runtime type -> T4 GPU)"
    from google.colab import userdata
    TOKEN = userdata.get("HF_TOKEN")
    assert TOKEN, "add HF_TOKEN in Colab Secrets (and accept the SD3.5-medium and FLUX.1-schnell licences)"
    HF = f"{BASE}/hf_cache"
    METRIC = RC.LPIPS2(device=DEVICE)
    import torch
    _x = torch.rand(1, 3, 64, 64, device=DEVICE) * 2 - 1; _y = (_x + 0.2 * torch.randn_like(_x)).clamp(-1, 1)
    _full = METRIC.m(_x, _y, retPerLayer=True)[1]
    assert abs(float(METRIC(_x, _y).mean()) - float(_full[1].mean())) < 1e-4 and float(METRIC(_x, _x).mean()) < 1e-6, "LPIPS layer-2 self-check failed"
    MODEL_REC = {}
    def GET_AE(name):
        vae = RC.load_ae(name, cache_dir=HF, token=TOKEN if D.AES[name]["gated"] else None, device=DEVICE)
        h = RC.weights_sha256(name, HF); want = D.AES[name]["weights_sha256"]
        assert want is None or h == want, f"{name}: weights sha256 {h} != pinned {want} - STOP"
        MODEL_REC[name] = {"revision": D.AES[name]["revision"], "weights_sha256": h, "pinned_hash_checked": want is not None}
        RN._w(f"{OUT}/models.json", MODEL_REC); return vae
    DIST = lambda vae, img: RC.distance(vae, METRIC, img, DEVICE)
    print("LPIPS layer-2 self-check OK | device", DEVICE)
"""

PREFLIGHT = r"""
if LAPTOP_DRYRUN:
    print("LAPTOP DRY RUN: real decoder / LPIPS checks NOT RUN (stand-ins); they are mandatory on Colab")
else:
    _im = K.load(RAW, S_ph[0]["A"]); _h, _w = _im.shape[:2]; _c = 256
    _im = _im[(_h - _c) // 2:(_h - _c) // 2 + _c, (_w - _c) // 2:(_w - _c) // 2 + _c] if min(_h, _w) >= _c else _im
    REAL_CHECKS = {"lpips_layer2_selfcheck": "OK (cell G)", "image": S_ph[0]["A"], "decoders": {}}
    for _name in D.BANK + [D.HELD_OUT_AE]:
        _v = GET_AE(_name)
        _r = RC.ae_selfcheck(_v, _im, DEVICE, metric=METRIC); _r.update(MODEL_REC[_name])
        REAL_CHECKS["decoders"][_name] = _r; RC.release(_v); del _v
        print("REAL VAE CHECK", _name, "| ok", _r["ok"], "| PSNR", _r["psnr_db"], "dB | LPIPS-2", _r.get("lpips2_mean"), "| weights", (_r["weights_sha256"] or "?")[:12], "| pinned hash checked", _r["pinned_hash_checked"])
    REAL_CHECKS["all_ok"] = all(r["ok"] for r in REAL_CHECKS["decoders"].values())
    RN._w(f"{OUT}/real_checks.json", REAL_CHECKS); sync_out("real checks")
    assert REAL_CHECKS["all_ok"], "STOP: a real decoder / LPIPS check failed - nothing was scored; send me this output"
    print("REAL DECODER AND LPIPS CHECKS PASSED:", list(REAL_CHECKS["decoders"]))
"""

SCORE_S = r"""
t0 = time.time()
RN.score_set(OUT, "S", S_ph, RAW, D.BANK, GET_AE, DIST, log=lambda m: (print(m), sync_out("scores S")))
sync_out("scores S"); print("S scored", round((time.time() - t0) / 60, 1), "min")
"""

FREEZE = r"""
FZ, SR = RN.selection(OUT, S_ph, F1_PRED); sync_out("freeze")
V = SR["combined"]
print("FROZEN. freeze sha256:", open(f"{OUT}/freeze.sha256").read())
print("VERDICT (training photos; exploratory):", V["verdict"], "|", V["criteria"])
for n_ in V["notes"]:
    print("  note:", n_)
print("B1 cross (PRIMARY, alpha 0.05):", {k: SR["B1_primary_cross"].get(k) for k in ("auc", "auc_ci95", "tpr", "fpr", "FP", "TN", "fpr_wilson95")}, "| known-decoder deploy:", SR["B1_primary_deploy_knowndecoder"].get("auc"))
print("B1 cross at alpha 0.10 (DIAGNOSTIC only, not a criterion):", {k: SR["alpha10_DIAGNOSTIC"]["B1_primary_cross"].get(k) for k in ("tpr", "fpr", "FP", "TN")})
print("thresholds for C / X (fixed from S):", {a: {k: round(v, 6) for k, v in SR["thresholds_for_C_X"][a].items() if k in ("cross", "deploy")} for a in ("primary", "diagnostic")})
print("vs CLIP/DINOv2 (AUC by condition):", SR.get("vs_clip_dino"))
"""

SECOND = r"""
RN.score_set(OUT, "C", C_ph, RAW, D.BANK, GET_AE, DIST, log=lambda m: (print(m), sync_out("scores C")))
CR = RN.second_look(OUT, "C", C_ph, "EXPLORATORY SECOND LOOK: photos previously evaluated"); sync_out("C")
print("C B1 cross (S thresholds, alpha 0.05):", {k: CR["B1_primary_cross"].get(k) for k in ("auc", "tpr", "fpr", "FP", "TN")})
"""

FLUX = r"""
if X_ph:
    RN.score_set(OUT, "X", X_ph, RAW, D.BANK + [D.HELD_OUT_AE], GET_AE, DIST, with_f1_matched=False, log=lambda m: (print(m), sync_out("scores X")))
    XR = RN.second_look(OUT, "X", X_ph, "EXPLORATORY: FLUX unseen generator (FLUX decoder held out)"); sync_out("X")
    print("B4 FLUX (deploy bank, no FLUX AE):", {k: XR["B4_flux_deploy_no_flux_ae"].get(k) for k in ("auc", "tpr", "fpr", "FP", "TN")}, "| FLUX-AE diagnostic AUC:", XR["flux_ae_DIAGNOSTIC"].get("auc"))
"""

REPORT = r"""
REP = RN.report(OUT, extra={"versions": DEP_VERSIONS, "package": {"path": PKG, "sha256": PKG_SHA, "version": PACKAGE_VERSION}, "laptop_dryrun": LAPTOP_DRYRUN,
                            "real_checks": (json.load(open(f"{OUT}/real_checks.json")) if os.path.exists(f"{OUT}/real_checks.json") else None),
                            "models": (json.load(open(f"{OUT}/models.json")) if os.path.exists(f"{OUT}/models.json") else None)})
sync_out("report")
bad = [os.path.relpath(p, OUT) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and ".tmp" not in os.path.basename(p)
       and not (os.path.exists(os.path.join(DEST, os.path.relpath(p, OUT))) and sha(os.path.join(DEST, os.path.relpath(p, OUT))) == sha(p))]
print(open(f"{OUT}/R3D10B_REPORT.md", encoding="utf-8").read()[:5000])
print("\nfiles on Drive not matching the VM copy:", bad)
print("\nR3-D10-b v2 COMPLETE: download My Drive/AAWF/phase2_store/r3d10b_aeroblade_v2 and send it to me." if not bad else "\nNOT COMPLETE: run this cell again.")
"""


def cells(pkg):
    md = lambda s: ("markdown", s.replace("@@PKG@@", pkg))
    code = lambda s: ("code", s.replace("@@PKG@@", pkg))
    return [md(INTRO), md("## 0. Runtime (T4), dependencies (lpips pinned)"), code(DEPS),
            md("## S. Drive, package, tests, write guard"), code(SETUP),
            md("## I. Inputs (read-only, checksum-verified) and partitions; AAWF-F1 out-of-fold CLIP/DINOv2 scores for the comparison"), code(INPUTS),
            md("## P. Frozen configuration"), code(CONFIG),
            md("## G. Decoders (gated via Colab Secrets), weight-hash integrity, LPIPS layer-2 self-check, GPU memory management"), code(MODELS),
            md("## V. Real decoder and LPIPS checks (**must pass before any scoring**): each AE downloaded, weights hash checked where pinned, one real-photo round trip finite with PSNR >= 18 dB, LPIPS layer-2 finite"), code(PREFLIGHT),
            md("## SC. Training-photo scoring: 3 training decoders, one at a time; resumable per decoder and photo"), code(SCORE_S),
            md("## N. Analysis on the training photos -> B1-B3 (+B5) -> verdict -> **write-once freeze**"), code(FREEZE),
            md("## C. Validation photos: exploratory second look"), code(SECOND),
            md("## X. FLUX: unseen generator, FLUX decoder held out (B4 qualifying)"), code(FLUX),
            md("## R. Report (Holm Q1-Q4, B4) and completion check"), code(REPORT)]
