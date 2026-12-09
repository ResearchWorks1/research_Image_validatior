"""Build R3-D9: resources, Colab notebook, package (all under experiments/r3d9/).
    .venv\\Scripts\\python.exe experiments\\r3d9\\build_r3d9.py
Package = v10 package members byte for byte + aawf_r3d8 (unchanged, from experiments/r3d8) + aawf_r3d9 + R3D9_PACKAGE_INFO.json.
"""
import datetime, hashlib, json, pathlib, re, sys, zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "r3d8"), str(HERE)]
from aawf_r3d9 import core as K  # noqa: E402

PACKAGE_VERSION = "phase2_r3d9_cpu_v1"
V10_ZIP, V10_SHA = ROOT / "dist" / "v10_proposed" / "aawf_colab_package.zip", "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"
R3D8_ZIP = ROOT / "experiments" / "r3d8" / "dist" / "aawf_r3d8_package.zip"
OUT_ZIP, NB_OUT = HERE / "dist" / "aawf_r3d9_package.zip", HERE / "colab" / "Phase2_R3D9_CPU_AlignedPairs.ipynb"
GENS = K.TRAIN_GENS + [K.HELDOUT]
RUN3_FILES = ["work_state_gpu.tar"] + [f"datasets/{n}.{x}" for n in ["f2_pilot_sources"] + [f"f2_pilot_{g}" for g in GENS] + [f"f2_vae_{g}" for g in GENS]
                                       for x in ("tar", "manifest.json")]
sha_b = lambda b: hashlib.sha256(b).hexdigest()


def resources():
    rec3 = json.load(open(ROOT / "data/colab_runs/phase2_run3_validation/import_record.json"))
    rec2 = json.load(open(ROOT / "data/colab_runs/phase2_run2_clean/import_record.json"))
    inputs = {"run3_validation": {f: rec3["files"][f]["sha256"] for f in RUN3_FILES}, "run2_clean": {"work_state.tar": rec2["files"]["work_state.tar"]["sha256"]},
              "source": "laptop import records, verified 2026-11-25", "v10_package_sha256": V10_SHA}
    d = HERE / "aawf_r3d9" / "resources"
    (d / "config.json").write_text(K.config_json(), encoding="utf-8")
    (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True), encoding="utf-8")
    assert (d / "vae_equivalence.json").exists(), "run tools/vae_equivalence.py first"


class NB:
    def __init__(self): self.cells = []
    def md(self, s): self.cells.append(("markdown", s.strip("\n")))
    def code(self, s): self.cells.append(("code", s.strip("\n")))
    def write(self, path):
        nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}},
              "nbformat": 4, "nbformat_minor": 0}
        for kind, src in self.cells:
            c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
            if kind == "code":
                c.update(execution_count=None, outputs=[])
            nb["cells"].append(c)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


def notebook():
    nb = NB()
    nb.md(rf"""
# AAWF Phase 2, R3-D9: aligned-pair pilot (authentic vs VAE reconstruction), **exploratory, CPU**
Approved 2026-11-25. **CPU runtime.** No image generation, no training of large models, no change to the F2 gate (0.65), splits, labels or evidence.

* Reads `phase2_store/run3_validation/` and `run2_clean/` **read-only** (copied to the VM, checksum-verified). Writes **only** to `phase2_store/r3d9_aligned/`.
* Order (enforced): config → stage 0 → features (S) → **all selection, thresholds, LODO and JPEG-history checks on the 119 training photos** → **write-once freeze** → validation (28 photos, once) → FLUX (exploratory) → TGIF SD2 (exploratory, separate) → report.
* VAE reconstructions are a **proxy** class, not fully AI-generated ground truth. Global AI detection only. Package `{PACKAGE_VERSION}`.
""")
    nb.md("## 0. Runtime and dependencies")
    nb.code(r'''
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
print("dependencies OK (no pip installs; onnxruntime not needed):", DEP_VERSIONS)
print(f"RAM {psutil.virtual_memory().total/1e9:.1f} GB | disk free {shutil.disk_usage('/content' if os.path.isdir('/content') else '.').free/1e9:.1f} GB")
''')
    nb.md("## S. Drive, package, tests, write guard")
    nb.code(rf'''
import os, json, glob, zipfile, hashlib, subprocess, time, tarfile
IN_COLAB = os.path.isdir("/content")
BASE = "/content" if IN_COLAB else os.path.abspath("colab_sim")
PACKAGE_VERSION = "{PACKAGE_VERSION}"
LAPTOP_DRYRUN = False          # laptop only: pseudo-validation from training photos + fake feature models; refused on Colab
if IN_COLAB:
    assert LAPTOP_DRYRUN is False, "pre-registered settings must not be changed on Colab"
    from google.colab import drive
    drive.mount("/content/drive")
STORE_ROOT = "/content/drive/MyDrive/AAWF/phase2_store" if IN_COLAB else os.path.abspath("colab_sim/phase2_store")
RUN3, RUN2 = f"{{STORE_ROOT}}/run3_validation", f"{{STORE_ROOT}}/run2_clean"
DEST = f"{{STORE_ROOT}}/r3d9_aligned"          # the ONLY Drive folder this notebook writes
OUT, INP, RAW, CODE_DIR = f"{{BASE}}/r3d9_out", f"{{BASE}}/r3d9_inputs", f"{{BASE}}/r3d9_raw", f"{{BASE}}/r3d9_code"
for d in (OUT, INP, RAW):
    os.makedirs(d, exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
PKG = None
for p in sorted(glob.glob(f"{{BASE}}/aawf_r3d9_package*.zip"), key=os.path.getmtime, reverse=True) + \
         sorted(glob.glob(f"{{BASE}}/drive/MyDrive/AAWF/aawf_r3d9_package*.zip"), key=os.path.getmtime, reverse=True):
    try:
        if json.loads(zipfile.ZipFile(p).read("R3D9_PACKAGE_INFO.json")).get("package_version") == PACKAGE_VERSION:
            PKG = p; break
    except Exception:
        pass
assert PKG, f"no {{PACKAGE_VERSION}} package found: upload aawf_r3d9_package.zip to My Drive/AAWF"
PKG_SHA = sha(PKG); INFO = json.loads(zipfile.ZipFile(PKG).read("R3D9_PACKAGE_INFO.json"))
shutil.rmtree(CODE_DIR, ignore_errors=True); zipfile.ZipFile(PKG).extractall(CODE_DIR)
_bad = [f for f, h in INFO["files"].items() if sha(os.path.join(CODE_DIR, f)) != h]
assert not _bad, f"package files do not match their checksums: {{_bad}}"
sys.path.insert(0, CODE_DIR)
for k in [k for k in sys.modules if k.startswith(("ai_detection_module", "aawf_r3d8", "aawf_r3d9"))]:
    del sys.modules[k]
for suite, n in INFO["expected_tests"].items():
    r = subprocess.run([sys.executable, "-m", suite], cwd=CODE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(suite, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    assert r.returncode == 0 and f"{{n}}/{{n}} passed" in r.stdout, f"{{suite}}: expected {{n}}/{{n}} tests to pass"
from aawf_r3d9 import core as K, runner as RN
from aawf_r3d8 import mitigation as M8
from ai_detection_module.data import progress, tgif_fetch, fgen_checks
assert open(f"{{CODE_DIR}}/aawf_r3d9/resources/config.json", encoding="utf-8").read() == K.config_json(), "config resource != code"
print("package", PKG, "| sha256", PKG_SHA, "| config sha256", K.config_sha256())
def _guard(path):
    a = os.path.abspath(path)
    assert a == os.path.abspath(DEST) or a.startswith(os.path.abspath(DEST) + os.sep), f"write outside r3d9_aligned refused: {{a}}"
    for ro in (RUN3, RUN2, f"{{STORE_ROOT}}/r3d8_mitigation"):
        assert not a.startswith(os.path.abspath(ro)), f"write into a read-only folder refused: {{a}}"
def sync_out(label=""):
    n = 0
    for p in glob.glob(f"{{OUT}}/**/*", recursive=True):
        if not os.path.isfile(p) or p.endswith(".tmp"):
            continue
        q = os.path.join(DEST, os.path.relpath(p, OUT)); _guard(q)
        if os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p) and sha(q) == sha(p):
            continue
        os.makedirs(os.path.dirname(q), exist_ok=True); shutil.copy2(p, q + ".tmp"); os.replace(q + ".tmp", q)
        assert sha(q) == sha(p), f"Drive copy differs: {{q}}"
        n += 1
    return n
if os.path.isdir(DEST):
    _r = 0
    for q in glob.glob(f"{{DEST}}/**/*", recursive=True):
        p = os.path.join(OUT, os.path.relpath(q, DEST))
        if os.path.isfile(q) and not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy2(q, p); _r += 1
    print("resumed from Drive:", _r, "files")
print("writes only to:", DEST)
''')
    nb.md("## I. Inputs (read-only copies, checksum-verified) and partitions")
    nb.code(r'''
INPUTS = json.load(open(f"{CODE_DIR}/aawf_r3d9/resources/inputs.json"))
for src_root, k in ((RUN3, "run3_validation"), (RUN2, "run2_clean")):
    for rel, want in INPUTS[k].items():
        dst = f"{INP}/{k}/{rel}"
        if not (os.path.exists(dst) and sha(dst) == want):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f"{src_root}/{rel}", dst)
        assert sha(dst) == want, f"{k}/{rel}: checksum differs from the verified laptop record - STOP and send me this"
print("inputs verified:", {k: len(INPUTS[k]) for k in ("run3_validation", "run2_clean")})
with tarfile.open(f"{INP}/run3_validation/work_state_gpu.tar") as t:
    G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith("manifests/")}
MAN = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
VAE = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
PHOTOS = K.photos_from_manifests(MAN, VAE)
S_ph, C_ph, X_ph = K.partition(PHOTOS)
assert (len(S_ph), len(C_ph), len(X_ph)) == (119, 28, 55), (len(S_ph), len(C_ph), len(X_ph))
need = {r["image_path"] for r in MAN} | {p[t] for p in PHOTOS for t in ("V", "Vp")}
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
    _pS, _pC = [], []                  # stratified: 10 + 4 training photos per generator (pseudo-validation from TRAINING photos)
    for _g in K.TRAIN_GENS:
        _gp = [p for p in S_ph if p["gen"] == _g]; _pS += _gp[:10]; _pC += [dict(p, split="validation") for p in _gp[10:14]]
    S_ph, C_ph = _pS, _pC
    X_ph = []                          # FLUX is not touched in a laptop dry run
print("photos S/C/X:", len(S_ph), len(C_ph), len(X_ph), "| by decoder (S):", {d: sum(p["decoder"] == d for p in S_ph) for d in K.ARCH})
print("VAE equivalence:", json.load(open(f"{CODE_DIR}/aawf_r3d9/resources/vae_equivalence.json"))["verdict"], "(SDXL vs PixArt)")
''')
    nb.md("## P. Pre-registered configuration (written before any result)")
    nb.code(r'''
CFG_SHA = RN.write_config(OUT); sync_out("config"); print("config sha256:", CFG_SHA)
''')
    nb.md("## 0R. Stage 0: reproduce 0.8345 and the run-3 VAE-control probe values (checks only; stops on mismatch)")
    nb.code(r'''
S0 = RN.stage0(OUT, MAN, VAE, RAW); sync_out("stage0")
print("H3", S0["h3_pooled"], S0["h3_ci95"], "| VAE controls", S0["vae_control_matched"], "| ok", S0["ok"])
assert S0["ok"], "STOP: stage 0 not reproduced - send me this output"
''')
    nb.md("## F. Feature models (pinned) and selection-set features (resumable)")
    nb.code(r'''
if LAPTOP_DRYRUN:
    class _Fake:
        def __init__(self, d): self.d = d
        def images(self, rgbs, native=False):
            import cv2
            v = np.stack([cv2.resize(r, (8, 8)).reshape(-1)[: self.d].astype(float) + 1 for r in rgbs]); return v / np.linalg.norm(v, axis=1, keepdims=True)
    import numpy as np
    MODELS = {"clip": _Fake(48), "dino": _Fake(64)}
else:
    import numpy as np
    MODELS = {"clip": fgen_checks.Clip(*K.CLIP_MODEL, device="cpu", cache_dir=f"{BASE}/hf_cache"), "dino": K.Dino(cache_dir=f"{BASE}/hf_cache")}
t0 = time.time()
RN.compute_features(OUT, "S", S_ph, RAW, MODELS); sync_out("features S")
print("S features ready", round((time.time() - t0) / 60, 1), "min")
''')
    nb.md("## SEL. Selection on the training photos only: C1 probes, grouped nested CV, thresholds, LODO, JPEG history → **write-once freeze**")
    nb.code(r'''
FZ, SR = RN.selection(OUT, S_ph); sync_out("freeze")
print("FROZEN. primary TV backbone:", FZ["primary_TV_backbone"], "| freeze sha256:", open(f"{OUT}/freeze.sha256").read())
print("C1 (H1):", {s: SR["C1"][s]["H1"] for s in SR["C1"]}, "| C5 by seed:", SR["C5_pass_by_seed"], "| C6 by seed:", SR["C6_pass_by_seed"])
''')
    nb.md("## C. Validation (28 photos, opened once after the freeze; never used to retune)")
    nb.code(r'''
RN.compute_features(OUT, "C", C_ph, RAW, MODELS); sync_out("features C")
CR, VD = RN.evaluate_C(OUT, C_ph); sync_out("validation")
print("VERDICT:", VD["verdict"], "| failed:", VD["failed"], "|", VD["notes"])
p = FZ["primary_TV_backbone"]
for c in ("TF", "TV", "TFV", "TFVm"):
    for s in FZ["seeds"]:
        r = CR["models"][f"{c}|{p}|{s}"]["E-AF"]
        print(f"  {c:5s} {p} s{s}: E-AF AUC {r['roc_auc']} {r.get('roc_auc_ci95')} | TPR {r['tpr']} FPR {r['fpr']} (TP/FN/FP/TN {r['TP']}/{r['FN']}/{r['FP']}/{r['TN']})")
print("Holm:", CR["hypotheses"]["holm"])
''')
    nb.md("## X. FLUX (exploratory only; after the freeze)")
    nb.code(r'''
if X_ph:
    RN.compute_features(OUT, "X", X_ph, RAW, MODELS); XR = RN.evaluate_X(OUT, X_ph); sync_out("flux")
    print({k: (v["E-AF"]["roc_auc"], v["E-AV_H1"]["roc_auc"]) for k, v in XR["models"].items() if k.startswith(("TV|", "TF|"))})
''')
    nb.md("## E. TGIF SD2 partial edits (exploratory, separate; a failure here does not affect the primary results)")
    nb.code(r'''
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
    ER = RN.evaluate_E(OUT, E_ph); sync_out("tgif")
    print("TGIF photos:", ER["by_variant"])
except Exception as e:
    print("TGIF exploratory module FAILED (recorded; primary results unaffected):", type(e).__name__, str(e)[:300])
    RN._w(f"{OUT}/E_failed.json", {"error": f"{type(e).__name__}: {e}"}); sync_out("tgif failed")
''')
    nb.md("## R. Report and completion check")
    nb.code(r'''
REP = RN.report(OUT, extra={"versions": {**DEP_VERSIONS, **M8.versions()}, "package": {"path": PKG, "sha256": PKG_SHA, "version": PACKAGE_VERSION},
                            "inputs_verified": INPUTS, "laptop_dryrun": LAPTOP_DRYRUN})
sync_out("report")
bad = [os.path.relpath(p, OUT) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith(".tmp")
       and not (os.path.exists(os.path.join(DEST, os.path.relpath(p, OUT))) and sha(os.path.join(DEST, os.path.relpath(p, OUT))) == sha(p))]
print(open(f"{OUT}/R3D9_REPORT.md", encoding="utf-8").read()[:5000])
print("\nfiles on Drive not matching the VM copy:", bad)
print("\nR3-D9 PILOT COMPLETE: download My Drive/AAWF/phase2_store/r3d9_aligned and send it to me." if not bad else "\nNOT COMPLETE: run this cell again.")
''')
    nb.write(NB_OUT)
    return NB_OUT


def package():
    assert sha_b(V10_ZIP.read_bytes()) == V10_SHA, "v10 package changed"
    files = {}
    with zipfile.ZipFile(V10_ZIP) as z:
        for n in z.namelist():
            if not n.endswith("/"):
                files[n] = z.read(n)
    with zipfile.ZipFile(R3D8_ZIP) as z:                  # aawf_r3d8 exactly as delivered in the R3-D8 package
        for n in z.namelist():
            if n.startswith("aawf_r3d8/"):
                files[n] = z.read(n)
    for p in sorted((HERE / "aawf_r3d9").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(HERE).as_posix()] = p.read_bytes()
    cnt = lambda f: len(re.findall(r"^@test\b", files[f].decode("utf-8"), re.M))
    info = {"package_version": PACKAGE_VERSION, "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "contains_v10_package_sha256": V10_SHA, "contains_aawf_r3d8_from": "experiments/r3d8/dist/aawf_r3d8_package.zip (e97d2459...)",
            "config_sha256": K.config_sha256(),
            "expected_tests": {"ai_detection_module.tests_phase2": cnt("ai_detection_module/tests_phase2.py"), "ai_detection_module.tests_run3": cnt("ai_detection_module/tests_run3.py"),
                               "aawf_r3d8.tests_r3d8": cnt("aawf_r3d8/tests_r3d8.py"), "aawf_r3d9.tests_r3d9": cnt("aawf_r3d9/tests_r3d9.py")},
            "files": {k: sha_b(v) for k, v in files.items()}}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("R3D9_PACKAGE_INFO.json", json.dumps(info, indent=1))
    h = sha_b(OUT_ZIP.read_bytes())
    (OUT_ZIP.parent / "aawf_r3d9_package.zip.sha256").write_text(h + "  aawf_r3d9_package.zip\n")
    return h, info


if __name__ == "__main__":
    resources(); print("notebook:", notebook()); h, info = package()
    print("package:", OUT_ZIP, "| sha256", h, "| files", len(info["files"]) + 1, "| tests", info["expected_tests"], "| config", info["config_sha256"])
