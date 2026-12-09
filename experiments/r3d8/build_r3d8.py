"""Build the R3-D8 CPU investigation: resources, Colab notebook and package (all under experiments/r3d8/).

    .venv\\Scripts\\python.exe experiments\\r3d8\\build_r3d8.py

Package = every member of the approved v10 package zip, byte for byte (ai_detection_module unchanged), plus aawf_r3d8/
and R3D8_PACKAGE_INFO.json. Nothing outside experiments/r3d8/ is written.
"""
import datetime
import hashlib
import json
import pathlib
import re
import sys
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
from aawf_r3d8 import mitigation as M  # noqa: E402

PACKAGE_VERSION = "phase2_r3d8_cpu_v1"
V10_ZIP = ROOT / "dist" / "v10_proposed" / "aawf_colab_package.zip"
V10_SHA = "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"
OUT_ZIP = HERE / "dist" / "aawf_r3d8_package.zip"
NB_OUT = HERE / "colab" / "Phase2_R3D8_CPU_Mitigation.ipynb"
RUN3_FILES = ["work_state_gpu.tar"] + [f"datasets/{n}.{x}" for n in ["f2_pilot_sources"] + [f"f2_pilot_{g}" for g in M.TRAIN_GENS + [M.HELDOUT]]
                                       for x in ("tar", "manifest.json")]


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def resources():
    rec3 = json.load(open(ROOT / "data" / "colab_runs" / "phase2_run3_validation" / "import_record.json"))
    rec2 = json.load(open(ROOT / "data" / "colab_runs" / "phase2_run2_clean" / "import_record.json"))
    inputs = {"run3_validation": {f: rec3["files"][f]["sha256"] for f in RUN3_FILES},
              "run2_clean": {"work_state.tar": rec2["files"]["work_state.tar"]["sha256"]},
              "source": "laptop import records (data/colab_runs/phase2_run3_validation, phase2_run2_clean), verified 2026-11-25",
              "v10_package_sha256": V10_SHA}
    d = HERE / "aawf_r3d8" / "resources"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text(M.config_json(), encoding="utf-8")
    (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True), encoding="utf-8")
    return inputs


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(("markdown", s.strip("\n")))

    def code(self, s):
        self.cells.append(("code", s.strip("\n")))

    def write(self, path):
        nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}, "colab": {"provenance": []}},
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
# AAWF Phase 2, R3-D8: CPU-only shortcut-mitigation investigation (**exploratory pilot**)
Approved 2026-11-25. **CPU runtime.** No image generation, no training, no change to the 0.65 gate, splits, labels or run-3 data.

* Reads `phase2_store/run3_validation/` and `run2_clean/` **read-only** (copied to the VM, checksum-verified).
* Writes **only** to `phase2_store/r3d8_mitigation/`.
* Order (enforced): config → stage 0 reproduction → selection on the 119 **training** pairs → **lock** → probe-R veto → validation (28 pairs) → FLUX (exploratory) → report.
* Run all; if the runtime disconnects, Run all again: finished arms and stages are skipped.
* Design: `docs/PHASE2_R3D8_MITIGATION_DESIGN.md`. Package `{PACKAGE_VERSION}`.
""")
    nb.md("## 0. Runtime and dependencies (checked before anything else)")
    nb.code(r'''
import importlib, platform, shutil, sys
REQUIRED = ["numpy", "cv2", "PIL", "sklearn", "scipy", "torch", "transformers", "psutil", "requests"]
_missing = []
for _m in REQUIRED:
    try:
        importlib.import_module(_m)
    except Exception as _e:
        _missing.append(f"{_m}: {_e}")
assert not _missing, f"missing dependencies: {_missing}"
# No pip installs on purpose: re-installing torch/transformers on Colab can break the runtime. onnxruntime is NOT needed
# here (no LaMa). Every version actually used is recorded in the report (reproducibility record).
import psutil
DEP_VERSIONS = {"python": platform.python_version(), **{m: getattr(importlib.import_module(m), "__version__", "?") for m in REQUIRED}}
print("dependencies OK:", DEP_VERSIONS)
print(f"RAM {psutil.virtual_memory().total/1e9:.1f} GB | disk free {shutil.disk_usage('/content' if __import__('os').path.isdir('/content') else '.').free/1e9:.1f} GB")
''')
    nb.md("## S. Drive, package, tests, write guard")
    nb.code(rf'''
import os, json, glob, zipfile, hashlib, subprocess, time, tarfile
IN_COLAB = os.path.isdir("/content")
BASE = "/content" if IN_COLAB else os.path.abspath("colab_sim")
PACKAGE_VERSION = "{PACKAGE_VERSION}"
B = 2000                       # bootstrap resamples (pre-registered)
ARMS_RUN = None                # None = the full pre-registered grid (laptop dry runs only may restrict it)
LEP_ALLOW_MISSING = False      # laptop dry runs only
if IN_COLAB:
    assert B == 2000 and ARMS_RUN is None and LEP_ALLOW_MISSING is False, "pre-registered settings must not be changed on Colab"
    from google.colab import drive
    drive.mount("/content/drive")
STORE_ROOT = "/content/drive/MyDrive/AAWF/phase2_store" if IN_COLAB else os.path.abspath("colab_sim/phase2_store")
RUN3, RUN2 = f"{{STORE_ROOT}}/run3_validation", f"{{STORE_ROOT}}/run2_clean"
DEST = f"{{STORE_ROOT}}/r3d8_mitigation"          # the ONLY Drive folder this notebook writes
OUT, INP, RAW, CODE_DIR = f"{{BASE}}/r3d8_out", f"{{BASE}}/r3d8_inputs", f"{{BASE}}/r3d8_raw", f"{{BASE}}/r3d8_code"
for d in (OUT, INP, RAW):
    os.makedirs(d, exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
PKG = None
for p in sorted(glob.glob(f"{{BASE}}/aawf_r3d8_package*.zip"), key=os.path.getmtime, reverse=True) + \
         sorted(glob.glob(f"{{BASE}}/drive/MyDrive/AAWF/aawf_r3d8_package*.zip"), key=os.path.getmtime, reverse=True):
    try:
        if json.loads(zipfile.ZipFile(p).read("R3D8_PACKAGE_INFO.json")).get("package_version") == PACKAGE_VERSION:
            PKG = p; break
    except Exception:
        pass
assert PKG, f"no {{PACKAGE_VERSION}} package found: upload aawf_r3d8_package.zip to My Drive/AAWF (see the guide)"
PKG_SHA = sha(PKG)
INFO = json.loads(zipfile.ZipFile(PKG).read("R3D8_PACKAGE_INFO.json"))
shutil.rmtree(CODE_DIR, ignore_errors=True)
zipfile.ZipFile(PKG).extractall(CODE_DIR)
_bad = [f for f, h in INFO["files"].items() if sha(os.path.join(CODE_DIR, f)) != h]
assert not _bad, f"package files do not match their checksums: {{_bad}}"
sys.path.insert(0, CODE_DIR)
for k in [k for k in sys.modules if k.startswith(("ai_detection_module", "aawf_r3d8"))]:
    del sys.modules[k]
for suite, n in INFO["expected_tests"].items():
    r = subprocess.run([sys.executable, "-m", suite], cwd=CODE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(suite, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    assert r.returncode == 0 and f"{{n}}/{{n}} passed" in r.stdout, f"{{suite}}: expected {{n}}/{{n}} tests to pass"
from aawf_r3d8 import mitigation as M, runner as RN
from ai_detection_module.data import progress, tgif_fetch, fgen_checks
assert open(f"{{CODE_DIR}}/aawf_r3d8/resources/config.json", encoding="utf-8").read() == M.config_json(), "config resource != code"
print("package", PKG, "| sha256", PKG_SHA, "| config sha256", M.config_sha256())

def _guard(path):
    a = os.path.abspath(path)
    assert a.startswith(os.path.abspath(DEST) + os.sep) or a == os.path.abspath(DEST), f"write outside r3d8_mitigation refused: {{a}}"
    for ro in (RUN3, RUN2):
        assert not a.startswith(os.path.abspath(ro)), f"write into read-only run folder refused: {{a}}"
def sync_out(label=""):
    """Copy new/changed files from the VM output folder to Drive (r3d8_mitigation only), verified by sha256."""
    n = 0
    for p in glob.glob(f"{{OUT}}/**/*", recursive=True):
        if not os.path.isfile(p) or p.endswith(".tmp"):
            continue
        q = os.path.join(DEST, os.path.relpath(p, OUT)); _guard(q)
        if os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p) and sha(q) == sha(p):
            continue
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy2(p, q + ".tmp"); os.replace(q + ".tmp", q)
        assert sha(q) == sha(p), f"Drive copy differs: {{q}}"
        n += 1
    return n
if os.path.isdir(DEST):                         # resume: bring earlier results back to the VM
    _r = 0
    for q in glob.glob(f"{{DEST}}/**/*", recursive=True):
        p = os.path.join(OUT, os.path.relpath(q, DEST))
        if os.path.isfile(q) and not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy2(q, p); _r += 1
    print("resumed from Drive:", _r, "files")
print("writes only to:", DEST)
''')
    nb.md("## I. Inputs (read-only copies, checksum-verified against the laptop import records)")
    nb.code(r'''
INPUTS = json.load(open(f"{CODE_DIR}/aawf_r3d8/resources/inputs.json"))
for src_root, key in ((RUN3, "run3_validation"), (RUN2, "run2_clean")):
    for rel, want in INPUTS[key].items():
        dst = f"{INP}/{key}/{rel}"
        if not (os.path.exists(dst) and sha(dst) == want):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f"{src_root}/{rel}", dst)
        assert sha(dst) == want, f"{key}/{rel}: checksum differs from the verified laptop record - STOP and send me this"
print("inputs verified:", {k: len(INPUTS[k]) for k in ("run3_validation", "run2_clean")})
def _members(tarp):
    with tarfile.open(tarp) as t:
        return {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name.endswith((".json", ".jsonl"))}
G = _members(f"{INP}/run3_validation/work_state_gpu.tar")
MAN = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
S_rows, C_rows, X_rows, A_BY_ID = M.partitions(MAN)
assert (len(MAN), len(S_rows), len(C_rows), len(X_rows)) == (460, 119, 28, 55), (len(MAN), len(S_rows), len(C_rows), len(X_rows))
need = {r["image_path"] for r in MAN}
for name, rel in {"f2_pilot_sources": "f2_sources", **{f"f2_pilot_{g}": f"f2/{g}" for g in M.TRAIN_GENS + [M.HELDOUT]}}.items():
    with tarfile.open(f"{INP}/run3_validation/datasets/{name}.tar") as t:
        for m in t:
            p = f"{rel}/{m.name}"
            if m.isfile() and p in need and not os.path.exists(f"{RAW}/{p}"):
                o = os.path.abspath(f"{RAW}/{p}"); assert o.startswith(os.path.abspath(RAW) + os.sep)
                os.makedirs(os.path.dirname(o), exist_ok=True)
                with t.extractfile(m) as s_, open(o, "wb") as d_:
                    d_.write(s_.read())
miss = [p for p in need if not os.path.exists(f"{RAW}/{p}")]
assert not miss, f"{len(miss)} images missing after extraction"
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
print("F2 rows:", len(MAN), "| S/C/X pairs:", len(S_rows), len(C_rows), len(X_rows), "| run-2 pair rows:", len(PAIR), "| frozen groups:", len(FROZEN))
''')
    nb.md("## P. Pre-registered configuration (written before any result)")
    nb.code(r'''
CFG_SHA = RN.write_config(OUT)
sync_out("config")
print("config sha256:", CFG_SHA, "|", len(M.ARMS), "arms,", sum(len(a["seeds"]) for a in M.ARMS), "evaluations per set")
''')
    nb.md("## 0R. Stage 0: reproduce the run-3 H3 result (0.8345 ± 0.005). Reproducibility check only; stops on mismatch")
    nb.code(r'''
p0 = f"{OUT}/stage0_reproduction.json"
if not os.path.exists(p0):
    t0 = time.time()
    rep = M.reproduce_h3(MAN, RAW)
    chk = M.check_reproduction(rep, M.CONFIG["reproduction_target"])
    RN._w(p0, {"reproduction": rep, "check": chk, "versions": M.versions(), "seconds": round(time.time() - t0, 1)})
    sync_out("stage0")
S0 = json.load(open(p0))
print("pooled", S0["reproduction"]["pooled"]["probe_auc"], S0["reproduction"]["pooled"]["ci95"], "| per generator", S0["reproduction"]["per_generator"])
print("check:", S0["check"]["ok"], "max abs diff", S0["check"]["max_abs_diff"])
assert S0["check"]["ok"], "STOP: the original result was not reproduced - nothing else runs. Send me this output."
''')
    nb.md("## LEP. Local-edit evidence data (TGIF **training** split, AI and non-AI edits; never test/validation or frozen groups)")
    nb.code(r'''
LSEL = M.lep_select(PAIR, FROZEN, M.CONFIG["lep"]["per_variant"])
TGIF = f"{RAW}/tgif"
by_v = {}
for r in LSEL:
    by_v.setdefault(r["variant"], []).append(r)
def _missing(rows):
    return [r for r in rows if not (os.path.exists(f"{RAW}/{r['image_path']}") and os.path.exists(f"{RAW}/{r['mask_path']}"))]
if _missing(LSEL):
    for v, rows in by_v.items():
        cats = sorted({r["image_path"].split("/")[3] for r in rows}); ids = sorted({int(r["coco_id"]) for r in rows})
        if _missing(rows):
            print(v, tgif_fetch.fetch(TGIF, v, "training", categories=cats, photo_ids=ids, progress=False).get("saved_files"))
    cats = sorted({r["mask_path"].split("/")[3] for r in LSEL}); ids = sorted({int(r["coco_id"]) for r in LSEL})
    print("masks", tgif_fetch.fetch(TGIF, "masks", "training", categories=cats, photo_ids=ids, progress=False).get("saved_files"))
miss = _missing(LSEL)
assert not miss or LEP_ALLOW_MISSING, f"{len(miss)} LEP files missing after download: {[r['sample_id'] for r in miss[:3]]}"
from PIL import Image
import numpy as np
LEP = []
for r in LSEL:
    if r in miss:
        continue
    img, mk = M.lep_prepare(np.asarray(Image.open(f"{RAW}/{r['image_path']}").convert("RGB")),
                            np.asarray(Image.open(f"{RAW}/{r['mask_path']}").convert("L")), r["sample_id"])
    LEP.append({"sample_id": r["sample_id"], "variant": r["variant"], "ai": r["variant"] in M.CONFIG["lep"]["variants_ai"],
                "mask_area": float(r["mask_area"]), "img": img, "mask": mk})
RN._w(f"{OUT}/lep_selection.json", [{"sample_id": r["sample_id"], "variant": r["variant"], "group_id": r["group_id"], "mask_area": r["mask_area"],
       "image_sha256": sha(f"{RAW}/{r['image_path']}") if r not in miss else None, "used": r not in miss} for r in LSEL])
sync_out("lep")
print("LEP images:", len(LEP), {v: sum(x["variant"] == v for x in LEP) for v in by_v}, "| small (<10 %):", sum(x["mask_area"] < 0.10 for x in LEP))
''')
    nb.md("## SEL-1. Selection set S: all pre-registered arms on the 119 **training** pairs (about 1.5–3 h; resumable per arm)")
    nb.code(r'''
S = M.load_set(S_rows, A_BY_ID, RAW, "S")
M.guard_selection(S)
CLIP = fgen_checks.Clip(M.CONFIG["probeC"]["model"], M.CONFIG["probeC"]["revision"], device="cpu", cache_dir=f"{BASE}/hf_cache")
ARMS = M.ARMS if ARMS_RUN is None else [M.ARM[a] for a in ARMS_RUN]
t0 = time.time()
RN.run_set(OUT, "S", S, ARMS, clip=CLIP, lep_items=LEP, B=B, on_done=lambda k: sync_out(k))
sync_out("S done")
print("S evaluations stored:", len(glob.glob(f"{OUT}/S/*.json")), "| minutes this session:", round((time.time() - t0) / 60, 1))
''')
    nb.md("## SEL-2. Criteria A1–A8, Holm, choice rule → **lock** (probe-R, validation and FLUX are still unopened)")
    nb.code(r'''
LOCK, CRIT = RN.select_and_lock(OUT, None if ARMS_RUN is None else ARMS_RUN)
sync_out("lock")
print("LOCKED CHOICE:", LOCK["chosen"], "| candidates:", LOCK["candidates"], "| lock sha256:", open(f"{OUT}/selection_frozen.sha256").read())
for a, v in CRIT.items():
    print(f"  {a:10s} {'CANDIDATE' if v['candidate'] else 'fails ' + ','.join(k for k, ok in v['criteria'].items() if not ok):28s} "
          f"AUC by seed {v['auc_by_seed']} | Holm p {v['p_holm']:.4f} | PSNR {v['psnr_mean']}")
''')
    nb.md("## V. Probe-R veto (independent probe, opened only now)")
    nb.code(r'''
VT = RN.veto(OUT, S)
sync_out("veto")
print("probe-R B0:", VT["B0"], "| locked arm:", VT.get("chosen_by_seed"), "| VETO PASSED:", VT["veto_passed"])
''')
    nb.md("## C. Validation confirmation (28 pairs, opened once; never used to re-choose)")
    nb.code(r'''
C = M.load_set(C_rows, A_BY_ID, RAW, "C")
assert all(x["split"] == "validation" and x["generator"] in M.TRAIN_GENS for x in C["recs"])
CF = RN.confirm(OUT, S, C, clip=CLIP, B=B)
sync_out("confirmation")
print("VALIDATION:", CF["status"])
for a in [k for k in CF if k in M.ARM]:
    print(" ", a, "primary (fit S, score C):", {s: v["auc"] for s, v in CF[a]["primary_fit_S_score_C"].items()},
          "| probe-R:", {s: v["auc"] for s, v in CF[a]["probeR_fit_S_score_C"].items()})
''')
    nb.md("## X. FLUX (held out): EXPLORATORY ONLY, after the lock; never used for any rule")
    nb.code(r'''
X = M.load_set(X_rows, A_BY_ID, RAW, "X")
assert all(x["generator"] == M.HELDOUT for x in X["recs"])
FX = RN.flux(OUT, S, X, clip=CLIP, B=B)
sync_out("flux")
for a in [k for k in FX if k in M.ARM]:
    print(" ", a, {s: (v["within_flux_oof_probe10"]["auc"], v["probe10_fit_S_score_flux"]["auc"], (v.get("probeC_fit_S_score_flux") or {}).get("auc")) for s, v in FX[a].items()})
''')
    nb.md("## R. Report and completion check")
    nb.code(r'''
REP = RN.report(OUT, extra={"versions": {**DEP_VERSIONS, **M.versions()}, "package": {"path": PKG, "sha256": PKG_SHA, "version": PACKAGE_VERSION},
                            "inputs_verified": INPUTS, "notebook_settings": {"B": B, "ARMS_RUN": ARMS_RUN, "LEP_ALLOW_MISSING": LEP_ALLOW_MISSING}})
sync_out("report")
bad = [os.path.relpath(p, OUT) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith(".tmp")
       and not (os.path.exists(os.path.join(DEST, os.path.relpath(p, OUT))) and sha(os.path.join(DEST, os.path.relpath(p, OUT))) == sha(p))]
print(open(f"{OUT}/R3D8_REPORT.md", encoding="utf-8").read()[:6000])
print("\nfiles on Drive not matching the VM copy:", bad)
print("\nR3-D8 INVESTIGATION COMPLETE: download My Drive/AAWF/phase2_store/r3d8_mitigation and send it to me." if not bad
      else "\nNOT COMPLETE: Drive copy incomplete - run this cell again.")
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
    for p in sorted((HERE / "aawf_r3d8").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(HERE).as_posix()] = p.read_bytes()
    cnt = lambda f: len(re.findall(r"^@test\b", files[f].decode("utf-8"), re.M))
    info = {"package_version": PACKAGE_VERSION, "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "contains_v10_package_sha256": V10_SHA, "config_sha256": M.config_sha256(),
            "expected_tests": {"ai_detection_module.tests_phase2": cnt("ai_detection_module/tests_phase2.py"),
                               "ai_detection_module.tests_run3": cnt("ai_detection_module/tests_run3.py"),
                               "aawf_r3d8.tests_r3d8": cnt("aawf_r3d8/tests_r3d8.py")},
            "files": {k: sha_b(v) for k, v in files.items()}}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("R3D8_PACKAGE_INFO.json", json.dumps(info, indent=1))
    h = sha_b(OUT_ZIP.read_bytes())
    (OUT_ZIP.parent / "aawf_r3d8_package.zip.sha256").write_text(h + "  aawf_r3d8_package.zip\n")
    return h, info


if __name__ == "__main__":
    M.validate_config()
    resources()
    print("notebook:", notebook())
    h, info = package()
    print("package:", OUT_ZIP, "| sha256", h, "| files", len(info["files"]) + 1, "| tests", info["expected_tests"], "| config", info["config_sha256"])
