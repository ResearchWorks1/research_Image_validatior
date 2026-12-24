"""Generates the two run-3 notebooks (pilot mode). Edit cells here, then run:

    .venv\\Scripts\\python.exe tools\\build_run3_notebooks.py

  colab/Phase2_Run3_GPU_F2_Pilot.ipynb   GPU (free T4): F2 pilot generation, measurements, checks, VAE control
  colab/Phase2_Run3_CPU_Pilot.ipynb      CPU: reuse run 2, SD1/E2, probes with CIs, LaMa v2, fallback candidates, leakage
  colab/Phase2_Run3_GPU_PixArt_Diagnostic.ipynb   GPU: run-3 recovery diagnostic (T5 fix, 3 images; dataset untouched)
  colab/Phase2_Run3_GPU_FLUX_Diagnostic.ipynb     GPU: R3-D25 diagnostic (FLUX VAE decode dtype, 3 images; dataset untouched)

Both use RUN_ID 'run3_validation' in the same Drive store, with separate state files (work_state_gpu / _cpu).
Full generation is disabled: PILOT_ONLY is fixed to True and the notebooks refuse anything else.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE_VERSION = "phase2_v10_run3_flux_vae_dtype"     # PROPOSED (R3-D25); v8 (colab/, dist/) and v9 (*/v9_proposed) unchanged
OUT_DIR = ROOT / "colab" / "next_build"   # v10 outputs (colab/v10_proposed) are never overwritten; v10 builder: tools/archive_v10/


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(("markdown", s.strip("\n")))

    def code(self, s):
        self.cells.append(("code", s.strip("\n")))

    def write(self, name):
        nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}, "colab": {"provenance": []}},
              "nbformat": 4, "nbformat_minor": 0}
        for kind, src in self.cells:
            c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
            if kind == "code":
                c.update(execution_count=None, outputs=[])
            nb["cells"].append(c)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / name
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out, f"({len(self.cells)} cells)")


SETUP = r'''
import os, sys, shutil, platform, time, json, glob, zipfile, subprocess, hashlib
IN_COLAB = os.path.isdir("/content")
RUN_ID = "run3_validation"                    # do not change: both notebooks share this run folder
STATE_NAME = "__STATE__"                       # separate state file per notebook
PILOT_ONLY = True                              # full generation needs a separate approval; this notebook refuses it
assert PILOT_ONLY is True, "full dataset generation is not approved in this notebook"
FAIL_INJECTION = None                          # laptop dry runs only; leave None
BASE = "/content" if IN_COLAB else os.path.abspath("colab_sim")
WORK, RAW, OUTBOX = f"{BASE}/aawf_work/{RUN_ID}_{STATE_NAME}", f"{BASE}/aawf_data", f"{BASE}/aawf_outbox"
for d in (WORK, RAW, OUTBOX):
    os.makedirs(d, exist_ok=True)

# --- persistent store: Google Drive (the configuration that worked in run 2)
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    assert os.path.ismount("/content/drive") and os.path.isdir("/content/drive/MyDrive"), "Google Drive is not mounted"
STORE_ROOT = "/content/drive/MyDrive/AAWF/phase2_store" if IN_COLAB else os.path.abspath("colab_sim/phase2_store")

# --- package: newest /content upload first, then Drive; must be this notebook's package version
PACKAGE_VERSION = "__PKG__"
def _pkg_info(p):
    try:
        with zipfile.ZipFile(p) as z:
            return json.loads(z.read("ai_detection_module/PACKAGE_INFO.json"))
    except Exception:
        return None
_c = (sorted(glob.glob(f"{BASE}/aawf_colab_package*.zip"), key=os.path.getmtime, reverse=True)
      + sorted(glob.glob(f"{BASE}/drive/MyDrive/AAWF/aawf_colab_package*.zip"), key=os.path.getmtime, reverse=True))
PKG_ZIP = PKG_INFO = None
for _p in _c:
    _i = _pkg_info(_p)
    print("package candidate:", _p, "| version", (_i or {}).get("package_version"), "| built", (_i or {}).get("built_utc"))
    if PKG_ZIP is None and _i and _i.get("package_version") == PACKAGE_VERSION:
        PKG_ZIP, PKG_INFO = _p, _i
assert PKG_ZIP, f"no {PACKAGE_VERSION} package found: upload the NEW aawf_colab_package.zip (see the guide)"
CODE_DIR = f"{BASE}/code"
shutil.rmtree(f"{CODE_DIR}/ai_detection_module", ignore_errors=True); os.makedirs(CODE_DIR, exist_ok=True)
with zipfile.ZipFile(PKG_ZIP) as z:
    z.extractall(CODE_DIR)
_bad = [f for f, h in PKG_INFO["files"].items() if hashlib.sha256(open(os.path.join(CODE_DIR, f), "rb").read()).hexdigest() != h]
assert not _bad, f"package files do not match their checksums: {_bad}"
sys.path.insert(0, CODE_DIR)
for k in [k for k in sys.modules if k.startswith("ai_detection_module")]:
    del sys.modules[k]
for suite, n in PKG_INFO["expected_tests"].items():
    r = subprocess.run([sys.executable, "-m", f"ai_detection_module.{suite}"], cwd=CODE_DIR, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print(suite, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    assert r.returncode == 0 and f"{n}/{n} passed" in r.stdout, f"{suite}: expected {n}/{n} tests to pass"
print("using package", PKG_ZIP, "| sha256", hashlib.sha256(open(PKG_ZIP, "rb").read()).hexdigest()[:16])

from ai_detection_module.data import remote, backup, progress, runguard
SINK = remote.LocalSink(STORE_ROOT)
_t = f"{OUTBOX}/.store_probe_{STATE_NAME}.txt"; open(_t, "w").write(f"probe {time.time()}")
print("store write test:", remote.put_verified(SINK, _t, f"{RUN_ID}/.store_probe_{STATE_NAME}.txt"))
SYNC = remote.WorkSync(SINK, WORK, RUN_ID, min_interval=600, state_name=STATE_NAME)
print(SYNC.restore())
PR = progress.Progress(WORK)
def backup_dataset(name, src):
    man = backup.archive_dir(src, OUTBOX, name)
    if not (man.get("n_files") or man.get("files")):
        return {"name": name, "skipped": "empty"}
    tar = f"{OUTBOX}/{name}.tar"
    cs = SINK.checksum(f"{RUN_ID}/datasets/{name}.tar")
    if cs and cs[1] == remote.local_digest(tar, cs[0]):
        return {"name": name, "remote": "already up to date", "n_files": man.get("n_files")}
    return {"name": name, "n_files": man.get("n_files"), "uploaded": remote.push_archive(SINK, tar, f"{OUTBOX}/{name}.manifest.json", RUN_ID, name)}
def restore_dataset(name, target, run_id=RUN_ID):
    if not os.path.isdir(target) and remote.pull_archive(SINK, run_id, name, OUTBOX):
        return backup.restore_archive(OUTBOX, name, target)
    return 0
print(f"STORE: {SINK.kind} {STORE_ROOT} | RUN_ID {RUN_ID} | state {STATE_NAME} | pilot only")
'''


PRESERVE = r'''
# Run 3 recovery (approved 2026-11-22): preserve attempt 1 BEFORE anything in this run folder changes.
# Every attempt-1 store file is checked against the sha256 recorded on the laptop (resources/run3_attempt1_record.json)
# and copied to run3_validation/evidence/attempt1/ (verified). Already-preserved files are verified and skipped.
# A difference stops here: the store would no longer hold the attempt 1 that was analysed.
from ai_detection_module.data import recovery
REC = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/run3_attempt1_record.json"))
PRES = recovery.preserve_attempt(SINK, RUN_ID, REC, "evidence/attempt1", f"{OUTBOX}/preserve_tmp")
os.makedirs(f"{WORK}/reports", exist_ok=True)
progress.atomic_write_json(f"{WORK}/reports/attempt1_preservation.json", PRES)
_n = {}
for v in PRES["files"].values():
    k = "copied + verified" if isinstance(v, dict) else v
    _n[k] = _n.get(k, 0) + 1
print("attempt 1 preserved in", PRES["dest"], ":", _n)
'''


def setup(nb, state):
    nb.code(SETUP.replace("__STATE__", state).replace("__PKG__", PACKAGE_VERSION))


# =============================================================================================== GPU notebook
def gpu():
    nb = NB()
    nb.md(r"""
# AAWF Phase 2 run 3: F2 generation **pilot** (GPU, free Colab T4)
**No model training happens here. No full dataset generation: this notebook is fixed to the 240-photo pilot.**

| Stage | What it does |
|---|---|
| 0 | GPU / RAM / disk check, pinned library install |
| S | Drive store, package check (+ all tests), restore after a reset, Hugging Face token check (never printed) |
| P0 | Preserve run 3 attempt 1 (checksum-verified copy in `evidence/attempt1/`) before anything changes |
| R | Recovery gates: PixArt is regenerated only if attempt 1 is preserved, the PixArt diagnostic PASSED and you confirmed its images. FLUX (v9: 0 images) is reset once only if its v9 records are preserved, the FLUX diagnostic PASSED, you confirmed its images and approved R3-D25 for this package |
| G1 | Download the 240 pilot source photos (COCO train2017) with sha256 |
| G0 | Model component hashes: which weights are shared between generators (model-family bias check) |
| G2 | One generator at a time: download (measured) → encode prompts → free → generate (resumable units of 10) → VAE control → delete model cache. A generator with 0 accepted images ends with an error, never `ok` |
| G3 | Derivation and semantic checks (NCC / SSIM / pHash / CLIP, with random-pair baselines), CLIP semantic QC (R3-D23), review sheets |
| K | Pilot generation report + manifests |
| L | Dataset archives to Drive; every archive that cannot be made (no files) is listed and L ends with an error |
| Z | Completion check: verifies every required file inside the STORED state |

After a disconnect: reconnect, **Runtime → Run all**. Finished units are skipped; a generator that crashed the kernel is recorded and skipped (set `RETRY_CRASHED = True` to try it again).
""")
    nb.md("## 0. Runtime check and libraries (pinned versions)")
    nb.code(r'''
import os, shutil, subprocess, sys
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print("GPU:", r.stdout.strip() or "NONE - choose Runtime > Change runtime type > T4 GPU")
import psutil
print(f"RAM total {psutil.virtual_memory().total/1e9:.1f} GB | VM disk free {shutil.disk_usage('/content').free/1e9:.1f} GB")
!pip -q install "diffusers==0.42.1" "accelerate==1.15.0" "bitsandbytes==0.50.2" sentencepiece
''')
    nb.md("## S. Store, package, tests, restore, token check")
    setup(nb, "work_state_gpu")
    nb.code(r'''
# Hugging Face token: read from Colab Secrets (key icon on the left), name HF_TOKEN, "Notebook access" ON.
# It is never printed, written to a file, or stored in the notebook. Only gated models need it.
from google.colab import userdata
try:
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception as e:
    HF_TOKEN = None
    print("HF_TOKEN secret not available:", type(e).__name__)
from huggingface_hub import HfApi
from ai_detection_module.data import fgen
ACCESS = {}
for key, m in fgen.MODELS.items():
    try:
        HfApi(token=HF_TOKEN).model_info(m["repo"], revision=m["revision"], files_metadata=False)
        HfApi(token=HF_TOKEN).get_paths_info(m["repo"], ["model_index.json"], revision=m["revision"])
        ACCESS[key] = "ok"
    except Exception as e:
        ACCESS[key] = f"NO ACCESS ({type(e).__name__}) - accept the licence at https://huggingface.co/{m['repo']}"
print("model access:", ACCESS)
print("token present:", bool(HF_TOKEN), "(value not shown)")
''')
    nb.md("## P0. Preserve run 3 attempt 1 (before any change)")
    nb.code(PRESERVE)
    nb.md(r"""
## Settings
`GENERATORS` runs in this order, one model in memory at a time. FLUX.1-schnell goes last because it is the riskiest on a T4 (12.7 GB RAM).
""")
    nb.code(r'''
import collections, numpy as np, torch
from ai_detection_module.data import fgen, fgen_checks, fgen_select
GENERATORS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium", "flux1_schnell"]
UNIT_SIZE = 10
RETRY_CRASHED = False   # a crashed stage is retried only if True AND its approved recovery decision is on the store (R3-D24)
HF_CACHE = f"{BASE}/hf_cache"; os.makedirs(HF_CACHE, exist_ok=True)
SRC_DIR, EMB_DIR = f"{RAW}/f2_sources", f"{RAW}/f2_embeddings"
SEL = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/f2_selection.json"))
PILOT = [r for r in SEL["rows"] if r["pilot"]]
assert len(PILOT) == 240, len(PILOT)
print("pilot:", collections.Counter((r["generator"], r["split"]) for r in PILOT))
REQ = {"G1_sources": ["manifests/f2_sources.jsonl"], "G0_components": ["reports/f2_component_hashes.json"],
       "G3_checks": ["reports/f2_checks.json"],
       "K_report": ["reports/f2_pilot_generation_report.json", "manifests/f2_pilot_manifest.jsonl", "manifests/f2_rejects.jsonl",
                    "manifests/f2_vae_control.jsonl", "reports/f2_model_measurements.json"],
       "L_archives": ["reports/backup_index_gpu.json"]}
G = runguard.Guard(WORK, SYNC, required=REQ, fail_injection=FAIL_INJECTION, sync_on_start=True)
VERSIONS = fgen.library_versions(); print(VERSIONS)
# Recorded decisions (package) and YOUR approval records (store, run3_validation/decisions/<id>_approval.json)
DEC = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/run3_decisions.json", encoding="utf-8"))
PKG_SHA256 = hashlib.sha256(open(PKG_ZIP, "rb").read()).hexdigest()
APPROVALS = {}
for _k, _d in DEC["decisions"].items():
    if isinstance(_d, dict) and (_d.get("allows_retry_of_crashed_stages") or _d.get("allows_reset_of_generators")):
        _loc = f"{OUTBOX}/{_k}_approval.json"
        if SINK.get(recovery.approval_path(RUN_ID, _k), _loc):
            APPROVALS[_k] = json.load(open(_loc))
print("approval records on the store:", sorted(APPROVALS))
MEAS_P = f"{WORK}/reports/f2_model_measurements.json"
MEAS = json.load(open(MEAS_P)) if os.path.exists(MEAS_P) else {}
ARCH = {"f2_pilot_sources": SRC_DIR, **{f"f2_pilot_{k}": f"{RAW}/f2/{k}" for k in GENERATORS},
        **{f"f2_vae_{k}": f"{RAW}/f2_vae_control/{k}" for k in GENERATORS}}   # one archive per generator, uploaded as soon as it exists
for name, d in ARCH.items():
    n = restore_dataset(name, d)
    if n: print("restored", n, "files of", name)
# A unit whose images are gone (VM reset) and could not be restored is marked not-done and recomputed - never silently kept.
for stage in ("f2gen", "f2vae"):
    for u in PR.info(stage):
        rows = [r for f in u["files"] if "/rows/" in f for r in progress.read_jsonl(PR.resolve(f))]
        gone = [r for r in rows for k in ("image_path", "master_path", "native_path") if r.get(k) and not os.path.exists(os.path.join(RAW, r[k]))]
        if gone:
            PR.forget(stage, u["unit"][1:], f"{len(gone)} output files missing after a reset and not in a backup")
            print(stage, u["unit"][1:], "-> will be recomputed:", len(gone), "files missing")

# R. Recovery gate (approved 2026-11-22). PixArt is regenerated only if ALL hold: attempt 1 preserved (P0), the stored
# PixArt diagnostic says PASS, and you confirmed its images (last cell of the diagnostic notebook). Otherwise PixArt is
# left exactly as it is (and reported). SDXL, SD3.5 and FLUX are never reset here.
REGENERATE = {"pixart_sigma_512": ("attempt 1 invalid: T5 'wo' weights cast to fp16 overflowed (49 non-finite outputs, "
                                   "11 noise images); regenerated with the fixed loader (wo in fp32), embeddings v2")}
REGEN_MARKER = f"{WORK}/reports/regenerations.json"
DIAG_STORE = f"{RUN_ID}/diagnostics/pixart_t5_fix"
REGEN_STATUS = {}
for key, why in REGENERATE.items():
    n_units = -(-sum(1 for r in PILOT if r["generator"] == key) // UNIT_SIZE)
    ok_pres = os.path.exists(f"{WORK}/reports/attempt1_preservation.json")
    _rep, _vis = f"{OUTBOX}/diag_report.json", f"{OUTBOX}/diag_visual.json"
    ok_diag = bool(SINK.get(f"{DIAG_STORE}/report.json", _rep)) and json.load(open(_rep)).get("verdict") == "PASS"
    ok_vis = bool(SINK.get(f"{DIAG_STORE}/visual_confirmation.json", _vis)) and json.load(open(_vis)).get("confirmed") is True
    if ok_pres and ok_diag and ok_vis:
        REGEN_STATUS[key] = recovery.reset_generator(PR, key, n_units, why, RAW, EMB_DIR, REGEN_MARKER)
    else:
        REGEN_STATUS[key] = {"status": "NOT regenerated (conditions not met)", "preserved": ok_pres, "diagnostic_pass": ok_diag,
                             "visual_confirmed": ok_vis}
    print(key, "regeneration:", {k: v for k, v in REGEN_STATUS[key].items()
                                 if k in ("status", "attempt1_made", "attempt1_rejects", "preserved", "diagnostic_pass", "visual_confirmed")})

# R3-D25 (proposed 2026-11-24). FLUX finished in v9 with 6/6 units, 0 accepted images and 60 identical VAE-decode errors.
# It is reset ONCE for regeneration only if ALL hold: its v9 records are preserved and verified (evidence/flux_v9_attempt,
# run3_post_v9_flux_snapshot.py), the stored state still shows exactly that v9 result, the FLUX diagnostic says PASS, you
# confirmed its 3 images, and your R3-D25 approval record is bound to THIS package zip. Otherwise FLUX is left as it is.
FLUX = "flux1_schnell"
FLUX_DIAG_STORE, FLUX_V9 = f"{RUN_ID}/diagnostics/flux_vae_dtype_fix", f"{RUN_ID}/evidence/flux_v9_attempt"
_mk = json.load(open(REGEN_MARKER)) if os.path.exists(REGEN_MARKER) else {"resets": {}}
if FLUX in _mk.get("resets", {}):
    REGEN_STATUS[FLUX] = {"status": "already reset", **_mk["resets"][FLUX]}
else:
    _n = -(-sum(1 for r in PILOT if r["generator"] == FLUX) // UNIT_SIZE)
    _o = fgen.generator_outcome(PR, FLUX)
    ok_state = _o["units_done"] == _n and _o["accepted"] == 0 and _o["rejects"] == 60
    ok_snap = False
    _inv_p, _st_p = f"{OUTBOX}/flux_v9_inventory.json", f"{OUTBOX}/flux_v9_state_check.tar"
    if SINK.get(f"{FLUX_V9}/inventory.json", _inv_p):
        _inv = json.load(open(_inv_p))
        ok_snap = ((_inv.get("flux_v9") or {}).get("rejects") == 60 and bool(SINK.get(f"{FLUX_V9}/work_state_gpu.tar", _st_p))
                   and hashlib.sha256(open(_st_p, "rb").read()).hexdigest() == _inv["files"].get("work_state_gpu.tar"))
    _rep, _vis = f"{OUTBOX}/flux_diag_report.json", f"{OUTBOX}/flux_diag_visual.json"
    ok_diag = bool(SINK.get(f"{FLUX_DIAG_STORE}/report.json", _rep)) and json.load(open(_rep)).get("verdict") == "PASS"
    ok_vis = (ok_diag and bool(SINK.get(f"{FLUX_DIAG_STORE}/visual_confirmation.json", _vis))
              and json.load(open(_vis)).get("confirmed") is True
              and json.load(open(_vis)).get("report_sha256") == hashlib.sha256(open(_rep, "rb").read()).hexdigest())
    ok_dec, why_dec, _dk = recovery.reset_allowed(FLUX, DEC, APPROVALS, PACKAGE_VERSION, PKG_SHA256)
    if ok_state and ok_snap and ok_diag and ok_vis and ok_dec:
        REGEN_STATUS[FLUX] = recovery.reset_generator(
            PR, FLUX, _n, "v9: 0 accepted / 60 rejected - fp16 latents into the fp32 VAE (diffusers decode); fixed in v10 (R3-D25)",
            RAW, EMB_DIR, REGEN_MARKER, label="v9_attempt",
            extra={"decision": _dk, "approval": APPROVALS.get(_dk), "package_version": PACKAGE_VERSION, "package_sha256": PKG_SHA256,
                   "v9_outcome": _o, "v9_measurements": MEAS.get(FLUX), "v9_records": FLUX_V9})
        MEAS.pop(FLUX, None); progress.atomic_write_json(MEAS_P, MEAS)       # kept in the reset record and the v9 evidence copy
    else:
        REGEN_STATUS[FLUX] = {"status": "NOT regenerated (conditions not met)", "v9_state_as_recorded": ok_state,
                              "v9_records_preserved": ok_snap, "diagnostic_pass": ok_diag, "visual_confirmed": ok_vis,
                              "approval": why_dec}
print(FLUX, "R3-D25 reset:", {k: v for k, v in REGEN_STATUS[FLUX].items()
                               if k in ("status", "v9_attempt_made", "v9_attempt_rejects", "v9_state_as_recorded", "v9_records_preserved",
                                        "diagnostic_pass", "visual_confirmed", "approval", "decision")})
''')
    nb.md("## G1. Source photos (COCO train2017, original files, sha256)")
    nb.code(r'''
with G.stage("G1_sources"):
    import requests
    s = requests.Session(); rows = []; t0 = time.time()
    for r in PILOT:
        p = fgen.fetch_source(r, SRC_DIR, session=s)
        rows.append({"coco_id": r["coco_id"], "path": os.path.relpath(p, RAW), "bytes": os.path.getsize(p),
                     "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "license_name": r["license_name"], "flickr_url": r["flickr_url"]})
    old = {r["coco_id"]: r["sha256"] for r in progress.read_jsonl(f"{WORK}/manifests/f2_sources.jsonl")} if os.path.exists(f"{WORK}/manifests/f2_sources.jsonl") else {}
    changed = [r["coco_id"] for r in rows if r["coco_id"] in old and old[r["coco_id"]] != r["sha256"]]
    assert not changed, f"source photos changed since the first download (sha256): {changed[:5]}"
    progress.atomic_write_jsonl(f"{WORK}/manifests/f2_sources.jsonl", rows)
    print("backup:", backup_dataset("f2_pilot_sources", SRC_DIR))
    print(len(rows), "sources,", round(sum(r["bytes"] for r in rows) / 1e6, 1), "MB,", round(time.time() - t0), "s")
''')
    nb.md(r"""
## G0. Shared components between generators (model-family bias check)
Same sha256 = byte-identical weights (e.g. the same text encoder). Shared components mean the generators are not fully independent.
""")
    nb.code(r'''
with G.stage("G0_components"):
    H = {}
    for key in fgen.MODELS:
        try:
            H[key] = fgen.component_hashes(key, token=HF_TOKEN)
        except Exception as e:
            H[key] = {"error": f"{type(e).__name__}"}
    SHARED = fgen.shared_components({k: v for k, v in H.items() if "error" not in v})
    progress.atomic_write_json(f"{WORK}/reports/f2_component_hashes.json", {"hashes": H, "shared": SHARED})
    for s_ in SHARED:
        print("shared:", s_["models"], s_["files"][:3])
    print("models with errors:", [k for k, v in H.items() if "error" in v])
''')
    nb.md(r"""
## G2. Generate, one model at a time (resumable)
Each generator is its own guarded stage. A failure (e.g. out of memory) is recorded and the next generator still runs.
If the kernel itself dies (RAM), the stage is recorded as `crashed_previous_session` on the next start and skipped unless `RETRY_CRASHED = True`.
""")
    nb.code(r'''
GEN_STATUS = {}
# R3-D24: a stage killed in a previous session is retried only if RETRY_CRASHED is True AND a recorded decision for THIS
# package allows it AND your approval record (run3_validation/decisions/<id>_approval.json) is bound to THIS package.
# v10: a stage whose LATEST attempt crashed always goes through this gate (R3-D24 is bound to v9, so v10 does not retry a
# crash). An earlier crash is covered by an approved R3-D25 reset of that generator. The crash stays in the history.
CRASH_LOG_P = f"{WORK}/reports/crash_retries.json"
CRASH_LOG = json.load(open(CRASH_LOG_P)) if os.path.exists(CRASH_LOG_P) else []
def gen_done(key, sels):
    n = -(-len(sels) // UNIT_SIZE)
    return all(PR.done("f2gen", (key, k)) for k in range(n)) and PR.done("f2vae", (key,))
for key in GENERATORS:
    stage = f"G2_{key}"
    sels = [r for r in PILOT if r["generator"] == key]
    _last = (G.status.get(stage) or {}).get("status")
    _was_reset = (REGEN_STATUS.get(key) or {}).get("status") in ("reset", "already reset")
    if _last == "crashed_previous_session" or (G.crashed(stage) and _last != "ok" and not _was_reset):
        _ok, _why, _dk = recovery.crash_retry_allowed(stage, RETRY_CRASHED, DEC, APPROVALS, PACKAGE_VERSION, PKG_SHA256)
        CRASH_LOG.append({"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "retry_crashed": RETRY_CRASHED,
                          "allowed": _ok, "reason": _why, "decision": _dk, "package_version": PACKAGE_VERSION, "package_sha256": PKG_SHA256})
        progress.atomic_write_json(CRASH_LOG_P, CRASH_LOG)
        if not _ok:
            GEN_STATUS[key] = f"skipped: crashed in an earlier session (latest attempt: {_last}; recorded); not retried: {_why}"
            print(key, GEN_STATUS[key]); continue
        print(key, "RETRYING a stage that crashed in a previous session:", _why)
    if (G.status.get(stage) or {}).get("status") == "ok" and gen_done(key, sels) and fgen.generator_outcome(PR, key)["accepted"] > 0:
        GEN_STATUS[key] = "ok (done earlier)"; continue
    paths, meas = {}, {}
    try:
        with G.stage(stage):
            m = fgen.MODELS[key]
            _o = fgen.generator_outcome(PR, key)        # R3-D25: finished with 0 images -> error now, before any download
            if _o["units_done"] == -(-len(sels) // UNIT_SIZE) and _o["accepted"] == 0:
                raise fgen.NoAcceptedImages(f"{key}: all units finished earlier with 0 accepted images ({_o['rejects']} rejects; "
                                            f"{next(iter(_o['reject_reasons']), '')}) - not regenerated: see the R3-D25 reset line above", _o)
            with fgen.hf_token_env(HF_TOKEN if m["gated"] else None):
                with fgen.Meter("download") as md_:
                    paths["main"], meas["download_main"] = fgen.download(key, HF_CACHE, token=HF_TOKEN if m["gated"] else None)
                    if "aux_repo" in m:
                        paths["aux"], meas["download_aux"] = fgen.download(key, HF_CACHE, which="aux")
                meas["download_block"] = md_.res
            print(key, "downloaded", meas)
            backend = fgen.BACKENDS[key](paths, device="cuda", dtype=torch.float16)
            res = fgen.run_generator(key, sels, backend, SRC_DIR, RAW, RAW, EMB_DIR, PR, unit_size=UNIT_SIZE, versions=VERSIONS)
            meas.update(res.get("measure", {}))
            A_rows = [r for r in PR.gather_done("f2gen", "rows") if r["image_class"] == "A" and r.get("paired_generator") == key]
            fgen.run_vae_control(key, backend, A_rows, RAW, RAW, RAW, PR)
            print("backup:", backup_dataset(f"f2_vae_{key}", f"{RAW}/f2_vae_control/{key}"))
            backend.free(); del backend
            meas["disk_used_by_outputs_GB"] = round(fgen.dir_bytes(f"{RAW}/f2/{key}") / 1e9, 3)
            meas["cache_freed_GB"] = round(sum(fgen.delete_model_cache(HF_CACHE, rp) for rp in [m["repo"], m.get("aux_repo")] if rp) / 1e9, 2)
            meas["vm_disk_free_GB"] = round(shutil.disk_usage(BASE).free / 1e9, 1)
            MEAS[key] = meas; progress.atomic_write_json(MEAS_P, MEAS)
            print("backup:", backup_dataset(f"f2_pilot_{key}", f"{RAW}/f2/{key}"))
        GEN_STATUS[key] = "ok"
    except Exception as e:
        GEN_STATUS[key] = f"FAILED (recorded in stage_status.json): {type(e).__name__}: {str(e)[:300]}"
        MEAS.setdefault(key, {})["failure"] = GEN_STATUS[key]
        if getattr(e, "outcome", None) is not None:
            MEAS[key]["outcome"] = e.outcome
        if meas or getattr(e, "measure", None):                  # measurements of the failed run are kept, not lost
            MEAS[key]["failed_run_measure"] = {**meas, **(getattr(e, "measure", None) or {})}
        progress.atomic_write_json(MEAS_P, MEAS)
        try:
            backend.free()
        except Exception:
            pass
        import gc; gc.collect(); torch.cuda.empty_cache()
    print(key, "->", GEN_STATUS[key])
print(GEN_STATUS)
''')
    nb.md("## G3. Derivation and semantic checks (CLIP on GPU)")
    nb.code(r'''
with G.stage("G3_checks"):
    rows = PR.gather_done("f2gen", "rows")
    byid = {r["sample_id"]: r for r in rows}
    pairs = [(r, byid[r["paired_with"]]) for r in rows if r["image_class"] == "F" and r["paired_with"] in byid]
    clip = fgen_checks.Clip(fgen.CLIP_REPO, fgen.CLIP_REVISION, device="cuda", cache_dir=HF_CACHE)
    # R3-D23 CLIP semantic QC: separate criterion, versioned; mode 'flag' records only, 'enforce' rejects (stage semantic_qc in K)
    QCR = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc.json"))
    NC = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc_null_captions.json", encoding="utf-8"))
    qc = {"null": clip.texts([r["caption"] for r in NC["rows"]]), "alpha": QCR["alpha"], "mode": QCR["mode"]}
    PER, SUMM, DREJ = fgen_checks.check_pairs(pairs, RAW, clip=clip, review_dir=f"{WORK}/reviews/f2", qc=qc)
    del clip; torch.cuda.empty_cache()
    QC_FAIL = [{"sample_id": p["sample_id"], "generator": p["generator"], "clip_qc_p": p["clip_qc_p"]} for p in PER if not p["clip_qc_passed"]]
    QC_SUMMARY = {"version": QCR["version"], "alpha": QCR["alpha"], "mode": QCR["mode"], "status": QCR["status"],
                  "calibration_sha256": QCR["calibration"]["sha256"], "null_captions_sha256": NC["captions_sha256"],
                  "n_by_generator": dict(collections.Counter(p["generator"] for p in PER)),
                  "fail_by_generator": dict(collections.Counter(f["generator"] for f in QC_FAIL)), "failures": QC_FAIL}
    progress.atomic_write_jsonl(f"{WORK}/manifests/f2_pair_checks.jsonl", PER)
    progress.atomic_write_json(f"{WORK}/reports/f2_checks.json", {**SUMM, "derivation_rejects": DREJ, "clip_qc": QC_SUMMARY,
        "method": "NCC64 (reject >= 0.60), SSIM256, pHash (63 bit), CLIP ViT-B/32 image-image and text-image; baselines = random mismatched pairs; "
                  "CLIP semantic QC = per-image permutation p-value against 1,000 reference captions (R3-D23)"})
    print(json.dumps(SUMM["metrics"], indent=1)[:2500]); print("derivation rejects:", len(DREJ))
    print("CLIP semantic QC (R3-D23):", {k: QC_SUMMARY[k] for k in ("alpha", "mode", "n_by_generator", "fail_by_generator")})
''')
    nb.md("## K. Pilot generation report and manifests")
    nb.code(r'''
with G.stage("K_report"):
    rows, rej = PR.gather_done("f2gen", "rows"), PR.gather_done("f2gen", "rejects")
    CHK = json.load(open(f"{WORK}/reports/f2_checks.json"))
    drej = {d["sample_id"] for d in CHK["derivation_rejects"]}
    PCHK = {p["sample_id"]: p for p in progress.read_jsonl(f"{WORK}/manifests/f2_pair_checks.jsonl")}
    QC_MODE = (CHK.get("clip_qc") or {}).get("mode", "flag")
    qc_fail = {sid for sid, p in PCHK.items() if p.get("clip_qc_passed") is False}
    for r in rows:                                   # every F row carries its QC result (version, p, alpha, mode, passed)
        if r["image_class"] == "F" and r["sample_id"] in PCHK:
            r.update({k: v for k, v in PCHK[r["sample_id"]].items() if k.startswith("clip_qc_")})
    qc_rej = qc_fail - drej if QC_MODE == "enforce" else set()
    bad_groups = {r["group_id"] for r in rows if r["sample_id"] in drej or r["sample_id"] in qc_rej}
    acc = [r for r in rows if r["group_id"] not in bad_groups]
    rej_all = (rej + [dict(r, stage="source_relation", reason="NCC >= 0.60 with its source photo") for r in rows if r["sample_id"] in drej]
               + [dict(r, stage="semantic_qc", reason=f"CLIP QC p {r.get('clip_qc_p')} > alpha {r.get('clip_qc_alpha')} (R3-D23)")
                  for r in rows if r["sample_id"] in qc_rej])
    progress.atomic_write_jsonl(f"{WORK}/manifests/f2_pilot_manifest.jsonl", acc)
    progress.atomic_write_jsonl(f"{WORK}/manifests/f2_rejects.jsonl", rej_all)
    progress.atomic_write_jsonl(f"{WORK}/manifests/f2_vae_control.jsonl", PR.gather_done("f2vae", "rows"))
    unit_meas = {"|".join(u["unit"][1:]): u["info"].get("measure") for u in PR.info("f2gen")}
    REPORT = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID, "pilot_only": True, "versions": VERSIONS,
              "generator_status": GEN_STATUS, "access": ACCESS,
              "accepted_at_generation_by_generator": {g: fgen.generator_outcome(PR, g)["accepted"] for g in GENERATORS},
              "generators_without_accepted_images": [g for g in GENERATORS if fgen.generator_outcome(PR, g)["accepted"] == 0],
              "generation_outcome_by_generator": {g: fgen.generator_outcome(PR, g) for g in GENERATORS},
              "made_by_generator_split": {f"{g}|{s}": n for (g, s), n in collections.Counter((r["generator"], r["split"]) for r in acc if r["image_class"] == "F").items()},
              "rejects_by_generator_stage": {f"{g}|{s}": n for (g, s), n in collections.Counter((r.get("generator"), r.get("stage")) for r in rej_all).items()},
              "e1_qtables_match_fraction": round(float(np.mean([r["e1_qtables_match"] for r in acc if r["image_class"] == "F"] or [np.nan])), 4),
              "model_measurements": MEAS, "unit_measurements": unit_meas,
              "precision_by_model": {k: v.get("precision") for k, v in MEAS.items()},
              "invalid_outputs_by_model": {k: v.get("invalid_outputs") for k, v in MEAS.items()},
              "experimental_confounders": {"flux1_schnell": "transformer quantised to NF4 on the fly (D15, pilot only)",
                                           "all": "fp16 on T4 (D16); actual component dtypes in precision_by_model",
                                           "sdxl_base_1_0": "generated at ~0.79 MP and downscaled x0.625 (D17); investigated in the CPU notebook"},
              "storage_GB": {"f2_images": round(fgen.dir_bytes(f"{RAW}/f2") / 1e9, 3), "vae_control": round(fgen.dir_bytes(f"{RAW}/f2_vae_control") / 1e9, 3),
                             "sources": round(fgen.dir_bytes(SRC_DIR) / 1e9, 3), "embeddings_vm_only": round(fgen.dir_bytes(EMB_DIR) / 1e9, 3)},
              "component_sharing": json.load(open(f"{WORK}/reports/f2_component_hashes.json"))["shared"],
              "selection": {k: SEL[k] for k in ("salt", "split_rule", "exclusion_set_sizes", "pool_size")},
              "clip_qc": {**(CHK.get("clip_qc") or {}), "flagged_not_rejected": sorted(qc_fail - drej) if QC_MODE != "enforce" else [],
                          "rejected": sorted(qc_rej)},
              "text_encoder_precision_by_model": {k: (v.get("precision") or {}).get("text_encoders") for k, v in MEAS.items()},
              "embedding_validity_by_model": {k: (v.get("encode") or {}).get("embedding_validity") for k, v in MEAS.items()},
              "recovery": {"attempt1_evidence": f"{RUN_ID}/evidence/attempt1", "regeneration_gate": REGEN_STATUS,
                           "superseded_attempts": json.load(open(REGEN_MARKER)) if os.path.exists(REGEN_MARKER) else None,
                           "crash_retries": json.load(open(CRASH_LOG_P)) if os.path.exists(CRASH_LOG_P) else [],
                           "note": "attempt-1 rows, rejects, images and reports are preserved unchanged in the evidence copy"}}
    progress.atomic_write_json(f"{WORK}/reports/f2_pilot_generation_report.json", REPORT)
    progress.atomic_write_json(MEAS_P, MEAS)
    print(json.dumps({k: REPORT[k] for k in ("generator_status", "accepted_at_generation_by_generator", "generators_without_accepted_images",
                                             "made_by_generator_split", "rejects_by_generator_stage", "e1_qtables_match_fraction", "storage_GB")}, indent=1))
    print("CLIP QC flagged (not rejected):", REPORT["clip_qc"]["flagged_not_rejected"], "| rejected:", REPORT["clip_qc"]["rejected"])
''')
    nb.md("## L. Archives to Drive (images, sources, VAE control, review sheets)")
    nb.code(r'''
try:
    with G.stage("L_archives"):
        G.require("G1_sources", "G3_checks", "K_report")
        BK = {n: (backup_dataset(n, d) if os.path.isdir(d) else {"name": n, "skipped": "no output folder"}) for n, d in ARCH.items()}
        progress.atomic_write_json(f"{WORK}/reports/backup_index_gpu.json", BK)
        print(json.dumps(BK, indent=1, default=str)[:1500])
        NOT_ARCHIVED = {n: v["skipped"] for n, v in BK.items() if v.get("skipped")}    # R3-D25: never a silent skip
        if NOT_ARCHIVED:
            raise RuntimeError(f"{len(NOT_ARCHIVED)} required archive(s) not made (no files): {NOT_ARCHIVED}. "
                               "See generators_without_accepted_images in the K report.")
except RuntimeError as e:          # recorded as 'error' in stage_status.json; the completion check below still runs
    print("L_archives ERROR (recorded):", e)
''')
    nb.md("## Z. Completion check (reads the copy stored on Drive)")
    nb.code(r'''
PENDING = [f"recovery pending: {k} not regenerated ({v['status']})" for k, v in REGEN_STATUS.items() if v["status"].startswith("NOT")]
Z = G.completion_check(SINK, f"{RUN_ID}/{STATE_NAME}.tar",
                       archives=[f"{RUN_ID}/datasets/{n}" for n in ARCH], extra_problems=PENDING)
print(json.dumps({k: Z[k] for k in ("complete", "problems", "stage_status")}, indent=1))
print("\nGPU PILOT COMPLETE: run the CPU notebook next." if Z["complete"] else
      "\nGPU PILOT NOT COMPLETE: see 'problems' above and reports/stage_status.json (stored on Drive).")
''')
    nb.write("Phase2_Run3_GPU_F2_Pilot.ipynb")


# =============================================================================================== CPU notebook
def cpu():
    nb = NB()
    nb.md(r"""
# AAWF Phase 2 run 3: validation **pilot** (CPU)
Run this **after** the GPU notebook has finished. **No training. Frozen test split, labels and thresholds are not changed.**

| Stage | What it does |
|---|---|
| S | Drive store, package and tests, restore |
| R | Reuse run 2 read-only (state + archives): no TGIF pairing / non-AI / OpenSDI recomputation |
| A | TGIF pilot subset re-download (raw files are not archived) |
| F2 | Import the GPU pilot outputs from Drive |
| SD1 | Identify TGIF's processing of its originals (vs COCO val2017) → E2 |
| H3 | Shortcut probes: F gate pooled + per generator with 95 % CIs, transfer matrix, VAE control, source domain, metadata |
| I2 | LaMa v2: reference check (new conventions) + 20-example independent check + RGB control |
| FB2 | D2 fallback edits screened as **training candidates only** |
| J | Leakage (F2 vs every held-out set and TGIF) |
| K | Run-3 pilot report and manifests |
| L / Z | Archives and completion check |
""")
    nb.code(r'''
# Dependencies (fixed 2026-11-25): the v10 CPU notebook never installed onnxruntime, so I2 (LaMa) failed until it was
# installed by hand, with an unrecorded version. Now: pinned install, then every required module is imported BEFORE any stage.
import importlib, shutil, subprocess, sys
ONNXRUNTIME_VERSION = "1.32.0"
try:
    import onnxruntime as _ort
    _have = _ort.__version__
except ImportError:
    _have = None
if _have != ONNXRUNTIME_VERSION:
    assert _have is None, f"onnxruntime {_have} is already loaded: Runtime -> Restart session, then Run all"
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", f"onnxruntime=={ONNXRUNTIME_VERSION}"], check=True)
    importlib.invalidate_caches()
REQUIRED = ["numpy", "cv2", "PIL", "sklearn", "scipy", "requests", "psutil", "huggingface_hub", "onnxruntime"]
_missing = []
for _m in REQUIRED:
    try:
        importlib.import_module(_m)
    except Exception as _e:
        _missing.append(f"{_m}: {_e}")
assert not _missing, f"missing dependencies: {_missing}"
import onnxruntime, psutil
assert onnxruntime.__version__ == ONNXRUNTIME_VERSION, onnxruntime.__version__
DEP_VERSIONS = {m: getattr(importlib.import_module(m), "__version__", "?") for m in REQUIRED}
print("dependencies OK:", DEP_VERSIONS)
print(f"RAM {psutil.virtual_memory().total/1e9:.1f} GB | disk free {shutil.disk_usage('/content').free/1e9:.1f} GB")
''')
    setup(nb, "work_state_cpu")
    nb.md("## Settings")
    nb.code(r'''
import collections, re, numpy as np
from ai_detection_module.data import (tgif_fetch, probe, shortcuts, lama, policy, fgen, fgen_select, tgif_processing, registry)
SEED = 0
TGIF_ROOT, DERIVED = f"{RAW}/tgif", f"{RAW}/tgif_derived"
PILOT_TGIF = {"training": {"sd2-sp": ["toaster", "bottle"], "sd2-fr": ["cat"], "ps-sp": ["fork"], "sdxl-fr": ["wine glass"]},
              "testing": {"sd2-sp": ["elephant"], "sd2-fr": ["airplane"], "ps-sp": ["stop sign"], "sdxl-fr": ["stop sign"]},
              "validation": {"sd2-sp": None, "sd2-fr": None, "ps-sp": None, "sdxl-fr": None}}
RESD = f"{CODE_DIR}/ai_detection_module/data/resources"
REQ = {"R_reuse": ["reports/run2_reuse.json"], "F2_import": ["manifests/f2_pilot_manifest.jsonl"],
       "SD1_tgif_processing": ["reports/tgif_processing_fit.json"], "H3_probes": ["reports/f2_shortcuts_pilot.json"],
       "I2_lama": ["reports/lama_reference_v2.json", "reports/lama_multi_example_check.json"],
       "FB2_fallback": ["manifests/fallback_training_candidates.jsonl"], "J_leakage": ["reports/f2_leakage.json"],
       "K_report": ["reports/run3_pilot_report.json", "manifests/run3_pilot_manifest.jsonl"],
       "L_archives": ["reports/backup_index_cpu.json"]}
G = runguard.Guard(WORK, SYNC, required=REQ, fail_injection=FAIL_INJECTION, sync_on_start=True)
''')
    nb.md(r"""
## R. Reuse run 2 (read-only)
Run 2's pairing, non-AI and fallback units and its OpenSDI scan are copied in as **seeded** units (`seeded_from: run2_clean`),
so nothing is recomputed. Run 2's archives are downloaded, never written to.
""")
    nb.code(r'''
with G.stage("R_reuse"):
    import tarfile
    seeded = collections.Counter()
    if not PR.info("pair"):
        tmp = f"{OUTBOX}/run2_work_state.tar"
        assert SINK.get("run2_clean/work_state.tar", tmp), "run 2 state not found in the store"
        r2 = f"{RAW}/run2_state"; shutil.rmtree(r2, ignore_errors=True)
        with tarfile.open(tmp) as t:
            for m in t:
                out = os.path.abspath(os.path.join(r2, m.name))
                if m.isfile() and out.startswith(os.path.abspath(r2) + os.sep):
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with t.extractfile(m) as s_, open(out, "wb") as d_:
                        shutil.copyfileobj(s_, d_)
        P2 = progress.Progress(r2)
        for stage in ("pair", "nonai", "nonai_fallback", "opensdi_scan"):
            for u in P2.info(stage):
                unit = tuple(u["unit"][1:])
                outs = {}
                for f in u["files"]:
                    kind = f.split("/")[2]
                    outs[kind] = progress.read_jsonl(P2.resolve(f))
                PR.complete(stage, unit, outs, {**u.get("info", {}), "seeded_from": "run2_clean", "seeded_unit_time": u["time"]})
                seeded[stage] += 1
    restored = {n: restore_dataset(n, d, run_id="run2_clean") for n, d in {"tgif_derived_nonai": f"{DERIVED}/nonai",
                "tgif_derived_fallback": f"{DERIVED}/fallback", "tgif_derived_change": f"{DERIVED}/change"}.items()}
    progress.atomic_write_json(f"{WORK}/reports/run2_reuse.json", {"seeded_units": dict(seeded), "restored_archives_from_run2": restored,
                               "note": "run2_clean is read only; nothing is written under run2_clean/"})
    print("seeded:", dict(seeded), "| restored:", restored)
''')
    nb.md("## A. TGIF pilot subset (same as run 2; raw files are re-downloaded because they are not archived)")
    nb.code(r'''
with G.stage("A_fetch"):
    t0 = time.time(); logs = []
    for split in PILOT_TGIF:
        if not tgif_fetch.categories_in(TGIF_ROOT, "masks", split):
            logs.append(tgif_fetch.fetch(TGIF_ROOT, "masks", split))
    for split, folders in PILOT_TGIF.items():
        for folder, cats in folders.items():
            have = set(tgif_fetch.categories_in(TGIF_ROOT, folder, split))
            if cats is None and not have:
                logs.append(tgif_fetch.fetch(TGIF_ROOT, folder, split, first_n_categories=1))
            elif cats and set(cats) - have:
                logs.append(tgif_fetch.fetch(TGIF_ROOT, folder, split, categories=sorted(set(cats) - have)))
        need = set()
        for folder in folders:
            need |= set(tgif_fetch.categories_in(TGIF_ROOT, folder, split))
        miss = sorted(need - set(tgif_fetch.categories_in(TGIF_ROOT, "orig", split)))
        if miss:
            logs.append(tgif_fetch.fetch(TGIF_ROOT, "orig", split, categories=miss))
    progress.atomic_write_json(f"{WORK}/reports/tgif_fetch_rates.json", logs)
    ROWS = PR.gather("pair", "rows"); ROWS, _ = registry.dedupe_authentic(ROWS)
    miss = [r["image_path"] for r in ROWS if not os.path.exists(os.path.join(RAW, r["image_path"]))]
    assert not miss, f"{len(miss)} TGIF files of the seeded rows are missing, e.g. {miss[:3]}"
    print("TGIF rows:", len(ROWS), "| fetch seconds:", round(time.time() - t0), "| rates MB/s:", [l.get("member_MB_per_s") for l in logs])
''')
    nb.md("## F2. Import the GPU pilot outputs (read from Drive)")
    nb.code(r'''
with G.stage("F2_import"):
    import tarfile
    tmp = f"{OUTBOX}/gpu_state.tar"
    assert SINK.get(f"{RUN_ID}/work_state_gpu.tar", tmp), "GPU notebook state not found: run the GPU notebook first"
    gdir = f"{RAW}/gpu_state"; shutil.rmtree(gdir, ignore_errors=True)
    with tarfile.open(tmp) as t:
        for m in t:
            out = os.path.abspath(os.path.join(gdir, m.name))
            if m.isfile() and out.startswith(os.path.abspath(gdir) + os.sep):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with t.extractfile(m) as s_, open(out, "wb") as d_:
                    shutil.copyfileobj(s_, d_)
    GPU_COMPLETE = os.path.exists(f"{gdir}/reports/run_complete.json")
    for n, d in {"f2_pilot_sources": f"{RAW}/f2_sources", **{f"f2_vae_{k}": f"{RAW}/f2_vae_control/{k}" for k in fgen.MODELS},
                 **{f"f2_pilot_{k}": f"{RAW}/f2/{k}" for k in fgen.MODELS}}.items():
        print(n, "restored", restore_dataset(n, d))
    F2 = progress.read_jsonl(f"{gdir}/manifests/f2_pilot_manifest.jsonl")
    VAE = progress.read_jsonl(f"{gdir}/manifests/f2_vae_control.jsonl")
    os.makedirs(f"{WORK}/manifests", exist_ok=True)
    shutil.copy(f"{gdir}/manifests/f2_pilot_manifest.jsonl", f"{WORK}/manifests/f2_pilot_manifest.jsonl")
    miss = [r["image_path"] for r in F2 + VAE if not os.path.exists(os.path.join(RAW, r["image_path"]))]
    assert not miss, f"{len(miss)} F2 files missing after restore, e.g. {miss[:3]}"
    print("GPU run complete:", GPU_COMPLETE, "| F2 rows:", collections.Counter((r["generator"], r["image_class"]) for r in F2), "| VAE control:", len(VAE))
''')
    nb.md(r"""
## SD1. How did TGIF make its originals? → E2
About 40 TGIF originals (512 and 1024 versions) are compared with the same COCO val2017 files under every candidate transform.
E2 is used only if a transform is clearly identified (rule printed); otherwise E2 is recorded as not identified.
""")
    nb.code(r'''
with G.stage("SD1_tgif_processing"):
    import requests, io
    from PIL import Image
    origs = sorted({r["orig_path"] for r in ROWS if r["image_class"] == "P"}, key=lambda p: hashlib.sha256(p.encode()).hexdigest())
    pairs, used, sess = [], [], requests.Session()
    cdir = f"{RAW}/coco_val2017_sd1"; os.makedirs(cdir, exist_ok=True)
    for p in origs:
        if len(pairs) >= 40: break
        cid = tgif_fetch.coco_id_of(os.path.basename(p))
        cp = f"{cdir}/{cid:012d}.jpg"
        if not os.path.exists(cp):
            rr = sess.get(f"http://images.cocodataset.org/val2017/{cid:012d}.jpg", timeout=60)
            if rr.status_code != 200: continue
            open(cp, "wb").write(rr.content)
        pairs.append((np.asarray(Image.open(os.path.join(RAW, p)).convert("RGB")), np.asarray(Image.open(cp).convert("RGB"))))
        used.append({"tgif": p, "coco_val": os.path.basename(cp), "coco_sha256": hashlib.sha256(open(cp, "rb").read()).hexdigest()})
    FIT = tgif_processing.fit(pairs)
    progress.atomic_write_json(f"{WORK}/reports/tgif_processing_fit.json", {"fit": FIT, "pairs": used})
    E2_SPEC = (FIT.get("long_side") or {}).get("best_spec") if (FIT.get("long_side") or {}).get("identified") else None
    print(json.dumps({k: {kk: v[kk] for kk in ("pairs", "best", "best_median_psnr_db", "margin_to_second_db", "win_share", "identified")} for k, v in FIT.items()}, indent=1))
    print("E2 spec:", E2_SPEC or "NOT IDENTIFIED - E2 is skipped and recorded as such")
''')
    nb.md(r"""
## H3. Shortcut probes (exact method in docs/SHORTCUT_PROBE_METHOD.md)
* **Gate (approved, unchanged):** `matched` probe AUC, F2 vs same-source A, pooled over the three training generators, ≤ 0.65 on the point estimate.
* Reported with it: 95 % group-bootstrap CI (resampling source photos), per-generator results, transfer matrix, VAE control, source domain, metadata.
* The pilot is small (60 pairs per generator): per-generator CIs are wide and say so.
""")
    nb.code(r'''
with G.stage("H3_probes"):
    TRAIN_GENS = fgen_select.TRAIN_GENERATORS
    Fr = [r for r in F2 if r["image_class"] == "F"]; Ar = {r["sample_id"]: r for r in F2 if r["image_class"] == "A"}
    def table(rows, pol):
        return probe.feature_table(rows, RAW, pol, seed=SEED)
    def contrast(neg, pos, pol="matched", gate=None):
        rows = neg + pos; y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; g = [r["group_id"] for r in rows]
        return probe.probe_report(table(rows, pol), y, g, gate=gate, seed=SEED)
    OUT = {"method": "logistic regression on 10 image statistics, GroupKFold(5) by source photo, out-of-fold ROC-AUC; "
                     "95% CI = percentile bootstrap over source photos (2000); gate = point estimate <= 0.65 (matched policy)"}
    pool_F = [r for r in Fr if r["generator"] in TRAIN_GENS]; pool_A = [Ar[r["paired_with"]] for r in pool_F]
    OUT["gate_pooled_E1"] = {pol: contrast(pool_A, pool_F, pol, gate=0.65 if pol == "matched" else None) for pol in ("raw", "loader", "canonical", "matched")}
    OUT["per_generator_E1_matched"] = {g_: contrast([Ar[r["paired_with"]] for r in Fr if r["generator"] == g_],
                                                    [r for r in Fr if r["generator"] == g_], "matched", gate=0.65)
                                       for g_ in TRAIN_GENS if any(r["generator"] == g_ for r in Fr)}
    tabs = {}
    for g_ in [x for x in TRAIN_GENS if any(r["generator"] == x for r in Fr)]:
        f_ = [r for r in Fr if r["generator"] == g_]; a_ = [Ar[r["paired_with"]] for r in f_]
        rows = a_ + f_; tabs[g_] = (table(rows, "matched"), np.r_[np.zeros(len(a_)), np.ones(len(f_))], [r["group_id"] for r in rows])
    OUT["transfer_matrix_matched"] = probe.transfer_matrix(tabs) if len(tabs) > 1 else None
    # FLUX (held-out generator): reported separately, EXPLORATORY ONLY. Never used to choose preprocessing, policies or
    # thresholds; the 60 pilot FLUX photos are excluded from the final cross-generator evaluation (see K report).
    flux = [r for r in Fr if r["generator"] == fgen_select.HELDOUT_GENERATOR]
    if flux:
        fa = [Ar[r["paired_with"]] for r in flux]
        Xp = np.vstack([t[0] for t in tabs.values()]); yp = np.concatenate([t[1] for t in tabs.values()])
        Xf = table(fa + flux, "matched"); yf = np.r_[np.zeros(len(fa)), np.ones(len(flux))]
        from sklearn.metrics import roc_auc_score
        OUT["heldout_generator_exploratory"] = {
            "generator": fgen_select.HELDOUT_GENERATOR, "use": "exploratory report only - NOT used for any decision (user, 2026-11-21)",
            "flux_vs_own_source_matched": contrast(fa, flux, "matched"),
            "probe_fit_on_training_generators_scored_on_flux_auc": round(float(roc_auc_score(yf, probe._model().fit(Xp, yp).predict_proba(Xf)[:, 1])), 4) if len(tabs) else None,
            "confounder": "FLUX ran NF4-quantised in fp16 on a T4 (D15/D16)"}
    vae_by = collections.defaultdict(list)
    for r in VAE:
        if r["vae_of"] in TRAIN_GENS:                  # FLUX's VAE control stays in the held-out (exploratory) section
            vae_by[r["vae_of"]].append(r)
    OUT["vae_control_matched"] = {g_: contrast([Ar[v["paired_with"]] for v in vs if v["paired_with"] in Ar],
                                               [v for v in vs if v["paired_with"] in Ar], "matched")
                                  for g_, vs in vae_by.items()}
    # D17: does SDXL's downscale (x0.625, INTER_AREA) create its own high-frequency cue? Compare, against the SAME source
    # photos, (a) the stored downscaled SDXL images and (b) a crop-only variant of the native output (no resampling),
    # both E1-encoded with the source's tables.
    from PIL import Image
    sd = [r for r in Fr if r["generator"] == "sdxl_base_1_0"]
    if sd:
        cdir = f"{RAW}/f2_sdxl_croponly"; os.makedirs(cdir, exist_ok=True); crop_rows = []
        for r in sd:
            out = f"{cdir}/{r['coco_id']}__crop_e1.jpg"
            if not os.path.exists(out):
                nat = np.asarray(Image.open(os.path.join(RAW, r["native_path"])).convert("RGB"))
                H_, W_ = r["height"], r["width"]; t_, l_ = (nat.shape[0] - H_) // 2, (nat.shape[1] - W_) // 2
                spec, _ = fgen.source_jpeg_spec(os.path.join(RAW, Ar[r["paired_with"]]["image_path"]))
                open(out, "wb").write(fgen.encode_e1(np.ascontiguousarray(nat[t_:t_ + H_, l_:l_ + W_]), spec))
            crop_rows.append({**r, "image_path": os.path.relpath(out, RAW), "variant": "f2:sdxl_croponly_no_resample"})
        sa = [Ar[r["paired_with"]] for r in sd]
        hf = lambda rows: float(np.median(table(rows, "raw")[:, probe.FEATURES.index("hf_ratio")]))
        OUT["sdxl_resampling_investigation"] = {
            "downscaled_vs_source_matched": contrast(sa, sd, "matched"),
            "croponly_vs_source_matched": contrast(sa, crop_rows, "matched"),
            "hf_ratio_median_raw": {"source_A": round(hf(sa), 4), "sdxl_downscaled": round(hf(sd), 4), "sdxl_croponly": round(hf(crop_rows), 4)},
            "reading": "if downscaled separates clearly more than crop-only, the downscale adds a cue (D17)"}
    OUT["hf_ratio_median_raw_by_group"] = {g_: round(float(np.median(table([r for r in Fr if r["generator"] == g_], "raw")[:, probe.FEATURES.index("hf_ratio")])), 4)
                                           for g_ in TRAIN_GENS if any(r["generator"] == g_ for r in Fr)}
    OUT["hf_ratio_median_raw_by_group"]["source_A"] = round(float(np.median(table(list(pool_A), "raw")[:, probe.FEATURES.index("hf_ratio")])), 4)
    TG_A = [r for r in ROWS if r["image_class"] == "A"]; TG_N = PR.gather("nonai", "rows"); TG_P = [r for r in ROWS if r["image_class"] == "P"]
    rng = np.random.default_rng(SEED); pick = lambda rs, n: [rs[i] for i in rng.permutation(len(rs))[:n]]
    OUT["source_domain_matched"] = {"coco_train_A_E1_vs_tgif_A": contrast(pick(TG_A, 150), pick(list(pool_A), 150)),
                                    "F2_vs_tgif_A_N_P": contrast(pick(TG_A + TG_N + TG_P, 150), pick(pool_F, 150))}
    if E2_SPEC:
        from PIL import Image
        e2dir = f"{RAW}/f2_e2"; E2 = []
        for r in pool_F + pool_A:
            src = r["master_path"] if r["image_class"] == "F" else r["image_path"]
            out = f"{e2dir}/{r['sample_id'].replace('/', '__')}.png"
            if not os.path.exists(out):
                os.makedirs(e2dir, exist_ok=True)
                Image.fromarray(tgif_processing.apply(np.asarray(Image.open(os.path.join(RAW, src)).convert("RGB")), E2_SPEC)).save(out)
            E2.append({**r, "image_path": os.path.relpath(out, RAW), "encoding_policy": f"E2 {tgif_processing.spec_name(E2_SPEC)}", "format": "PNG"})
        e2F = [r for r in E2 if r["image_class"] == "F"]; e2A = [r for r in E2 if r["image_class"] == "A"]
        OUT["gate_pooled_E2"] = {"matched": contrast(e2A, e2F, "matched", gate=0.65)}
        OUT["source_domain_matched"]["coco_train_A_E2_vs_tgif_A"] = contrast(pick(TG_A, 150), pick(e2A, 150))
        progress.atomic_write_jsonl(f"{WORK}/manifests/f2_e2_rows.jsonl", E2)
    else:
        OUT["gate_pooled_E2"] = "E2 not identified (SD1): not run"
    OUT["metadata_E1"] = shortcuts.analyze(pool_F + pool_A, {"F2_vs_source_A": ({"A"}, {"F"})})
    progress.atomic_write_json(f"{WORK}/reports/f2_shortcuts_pilot.json", OUT)
    gm = OUT["gate_pooled_E1"]["matched"]
    print("F GATE (pooled, E1, matched):", {k: gm[k] for k in ("probe_auc", "ci95", "point_status", "ci_includes_gate", "n", "n_groups")})
    for g_, r in OUT["per_generator_E1_matched"].items():
        print(f"  {g_:18s} AUC {r['probe_auc']} CI {r['ci95']} n={r['n']}")
    if "sdxl_resampling_investigation" in OUT:
        sr = OUT["sdxl_resampling_investigation"]
        print("SDXL downscaled vs crop-only (AUC):", sr["downscaled_vs_source_matched"]["probe_auc"], sr["croponly_vs_source_matched"]["probe_auc"], sr["hf_ratio_median_raw"])
    if "heldout_generator_exploratory" in OUT:
        print("FLUX (held out, exploratory only):", OUT["heldout_generator_exploratory"]["flux_vs_own_source_matched"]["probe_auc"])
    print("source domain:", {k: (v["probe_auc"], v["ci95"]) for k, v in OUT["source_domain_matched"].items()})
''')
    nb.md(r"""
## I2. LaMa v2 (approved threshold 30 dB, unchanged)
L1: model-card reference with the corrected conventions (and the old ones, for the record).
L2: 20 TGIF **validation** originals + masks; ONNX vs the independent TorchScript implementation; every example ≥ 30 dB (full frame).
L3: the old RGB convention on the same inputs (must be worse). LaMa stays excluded; no LaMa edits are made in the pilot.
""")
    nb.code(r'''
with G.stage("I2_lama"):
    from PIL import Image
    m3 = lama.LamaONNX(conv=lama.CONV_RUN3); L1 = m3.verify_reference()
    m12 = lama.LamaONNX(conv=lama.CONV_RUN12); L1_old = m12.verify_reference()
    progress.atomic_write_json(f"{WORK}/reports/lama_reference_v2.json", {"run3_conventions": L1, "run12_conventions": L1_old, "threshold_db": 30.0,
                               "passed": L1["psnr_vs_reference_db"] >= 30.0})
    print("L1 run-3 conventions:", L1["psnr_vs_reference_db"], "dB (inside", L1["psnr_inside_mask_db"], ") | old:", L1_old["psnr_vs_reference_db"])
    ts_path, ts_md5 = lama.download_torchscript(f"{RAW}/lama_ts")
    ts = lama.LamaTorchScript(ts_path)
    cand = sorted({(r["orig_path"], r["mask_path"]) for r in ROWS if r["split"] == "validation" and r["image_class"] == "P"},
                  key=lambda k: hashlib.sha256("|".join(k).encode()).hexdigest())
    ex = []
    for o, mk in cand:
        if len(ex) >= 20: break
        w = lama.window512(np.asarray(Image.open(os.path.join(RAW, o)).convert("RGB")), np.asarray(Image.open(os.path.join(RAW, mk)).convert("L")))
        if w is not None:
            ex.append({"id": f"{o}|{mk}", "img512": w[0], "mask512": w[1]})
    L2 = lama.multi_example_check(m3, ts, ex, threshold_db=30.0, control_conv=lama.CONV_RUN12)
    L2["torchscript"] = {"url": lama.TS_URL, "md5": ts_md5, "md5_expected": lama.TS_MD5}
    L2["onnxruntime_version"] = onnxruntime.__version__          # recorded (was missing in v10)
    progress.atomic_write_json(f"{WORK}/reports/lama_multi_example_check.json", L2)
    LAMA_OK = bool(L1["psnr_vs_reference_db"] >= 30.0 and L2["passed"])
    print("L2:", {k: L2[k] for k in ("n_examples", "passed", "full_raw_db", "inside_mask_db", "control_full_raw_db", "control_is_worse")})
    print("LaMa validation passed:", LAMA_OK, "| LaMa stays excluded from evaluation in this pilot either way (no edits made)")
''')
    nb.md("## FB2. D2 fallback edits: training candidates only (approved 2026-11-21)")
    nb.code(r'''
with G.stage("FB2_fallback"):
    q = json.load(open(f"{RESD}/run1_n_quality.json"))
    fb = PR.gather("nonai_fallback", "rows"); allr = ROWS + PR.gather("nonai", "rows") + fb
    arch = list(json.load(open(f"{OUTBOX}/tgif_derived_fallback.manifest.json"))["files"])
    CAND, cc, mins = policy.fallback_training_candidates(fb, allr, [{"identical_out_mask": q["min_identical_out_mask"],
                                                                    "changed_in_mask": q["min_changed_in_mask"]}], archive_files=arch)
    progress.atomic_write_jsonl(f"{WORK}/manifests/fallback_training_candidates.jsonl", CAND)
    print(cc, mins)
''')
    nb.md("## J. Leakage: F2 photos vs every held-out set, TGIF and each other")
    nb.code(r'''
with G.stage("J_leakage"):
    idx = json.load(open(f"{RESD}/opensdi_entire_index.json")); ext = json.load(open(f"{RESD}/external_ids.json"))
    scan_nums = {k["num"] for k in PR.gather("opensdi_scan", "rows") if k.get("num") is not None}
    EX = fgen_select.exclusion_sets(idx, ext, scan_nums)
    f2_ids = {int(r["coco_id"]) for r in F2}
    split_of = collections.defaultdict(set)
    for r in F2: split_of[r["group_id"]].add(r["split"])
    md5 = collections.Counter(r["pixel_md5"] for r in F2 + ROWS if r.get("pixel_md5"))
    LEAK = {"f2_photos": len(f2_ids), "overlap_with_heldout": {k: len(f2_ids & v) for k, v in EX.items()},
            "groups_in_multiple_splits": sum(1 for v in split_of.values() if len(v) > 1),
            "f2_groups_in_tgif": len({r["group_id"] for r in F2} & {r["group_id"] for r in ROWS}),
            "exact_pixel_duplicates": sum(1 for v in md5.values() if v > 1)}
    LEAK["ok"] = not any(LEAK["overlap_with_heldout"].values()) and not LEAK["groups_in_multiple_splits"] and not LEAK["f2_groups_in_tgif"] and not LEAK["exact_pixel_duplicates"]
    progress.atomic_write_json(f"{WORK}/reports/f2_leakage.json", LEAK); print(LEAK)
''')
    nb.md("## K. Run-3 pilot report (guarded: written first, then checked)")
    nb.code(r'''
with G.stage("K_report"):
    progress.atomic_write_jsonl(f"{WORK}/manifests/run3_pilot_manifest.jsonl", F2)
    rd = lambda n: json.load(open(f"{WORK}/reports/{n}.json"))
    REPORT = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID, "pilot_only": True, "gpu_run_complete": GPU_COMPLETE,
              "run2_reuse": rd("run2_reuse"), "tgif_processing": rd("tgif_processing_fit")["fit"], "f2_shortcuts": rd("f2_shortcuts_pilot"),
              "lama_reference_v2": rd("lama_reference_v2"), "lama_multi_example": {k: v for k, v in rd("lama_multi_example_check").items() if k != "examples"},
              "lama_validation_passed": LAMA_OK, "lama_accepted_for_evaluation": False,
              "fallback_training_candidates": cc, "f2_leakage": rd("f2_leakage"),
              "thresholds": {"f_gate": 0.65, "lama_db": 30.0, "ncc_max": 0.60, "changed": "none"},
              "pilot_photo_use": {
                  "training_generator_pilot_groups": sorted({r["group_id"] for r in F2 if r.get("generator") in fgen_select.TRAIN_GENERATORS}),
                  "flux_pilot_groups": sorted({r["group_id"] for r in F2 if r.get("generator") == fgen_select.HELDOUT_GENERATOR}),
                  "rule": ("D21: the pilot's 180 training-generator pairs are exploratory; the decision-grade gate is computed on the full "
                           "training split EXCLUDING these pilot groups. Any preprocessing choice made from pilot results (D7) is logged; "
                           "the final cross-generator evaluation uses FLUX photos NOT used in the pilot (selection ranks >= 60).")},
              "pilot_driven_decisions": [{"decision": "D7 E1 vs E2", "status": "open", "informed_by": "gate_pooled_E1/E2 and source_domain_matched on training generators only"},
                                         {"decision": "D17 SDXL downscaling", "status": "open", "informed_by": "sdxl_resampling_investigation"},
                                         {"decision": "D8", "status": "open", "informed_by": "gate + vae_control_matched (training generators only)"}]}
    progress.atomic_write_json(f"{WORK}/reports/run3_pilot_report.json", REPORT)
    print("report written")
''')
    nb.md("## L. Archives  /  Z. Completion check")
    nb.code(r'''
with G.stage("L_archives"):
    G.require("R_reuse", "F2_import", "SD1_tgif_processing", "H3_probes", "I2_lama", "FB2_fallback", "J_leakage", "K_report")
    BK = {n: backup_dataset(n, d) for n, d in {"f2_pilot_e2": f"{RAW}/f2_e2", "sd1_coco_val_evidence": f"{RAW}/coco_val2017_sd1"}.items()}
    progress.atomic_write_json(f"{WORK}/reports/backup_index_cpu.json", BK); print(BK)
Z = G.completion_check(SINK, f"{RUN_ID}/{STATE_NAME}.tar", archives=[f"{RUN_ID}/datasets/sd1_coco_val_evidence"])
print(json.dumps({k: Z[k] for k in ("complete", "problems", "stage_status")}, indent=1))
print("\nCPU PILOT COMPLETE: send me the run3_validation folder (see the guide)." if Z["complete"] else "\nCPU PILOT NOT COMPLETE: see problems above.")
''')
    nb.write("Phase2_Run3_CPU_Pilot.ipynb")


# =============================================================================================== PixArt diagnostic (recovery)
def diag():
    nb = NB()
    nb.md(r"""
# AAWF Phase 2 run 3 recovery: PixArt-Σ T5 diagnostic (GPU, free Colab T4, about 20-30 min)
**Approved 2026-11-22. This notebook does NOT generate or change any dataset.** It writes only to
`run3_validation/evidence/attempt1/` (verified copy of attempt 1) and `run3_validation/diagnostics/pixart_t5_fix/`.

| Step | What it does |
|---|---|
| S | Drive store, package check (+ all tests). Own state file `work_state_pixart_diag` (never touches `work_state_gpu`) |
| P0 | Preserve run 3 attempt 1: every file checked against the laptop record, copied and verified |
| D1 | Download PixArt-Σ 512-MS + its T5/VAE repo (pinned commits) |
| D2 | Encode all 60 pilot prompts twice: attempt-1 loader (all fp16) and fixed loader (T5 `wo` in fp32). Counts non-finite embeddings |
| D3 | 3 images with the fixed encoder (2 prompts that gave NaN in attempt 1, 1 that gave noise), production code path, plus the same latents decoded by the VAE in fp16 and fp32 |
| D4 | CLIP semantic QC (R3-D23) on the 3 images, side-by-side sheet, verdict, upload |
| V | **Your visual confirmation** (only if the 3 images clearly show their prompts) |

PixArt is regenerated later by the GPU pilot notebook **only** if: attempt 1 is preserved, the verdict here is PASS, and you confirmed in cell V.
""")
    nb.md("## 0. Runtime check and libraries (pinned versions)")
    nb.code(r'''
import os, shutil, subprocess, sys
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print("GPU:", r.stdout.strip() or "NONE - choose Runtime > Change runtime type > T4 GPU")
import psutil
print(f"RAM total {psutil.virtual_memory().total/1e9:.1f} GB | VM disk free {shutil.disk_usage('/content').free/1e9:.1f} GB")
!pip -q install "diffusers==0.42.1" "accelerate==1.15.0" "bitsandbytes==0.50.2" sentencepiece
''')
    nb.md("## S. Store, package, tests")
    setup(nb, "work_state_pixart_diag")
    nb.md("## P0. Preserve run 3 attempt 1 (before any change)")
    nb.code(PRESERVE)
    nb.md("## D1. Settings and PixArt download (pinned)")
    nb.code(r'''
import collections, numpy as np, torch
from PIL import Image
from ai_detection_module.data import fgen, fgen_checks, clip_qc
KEY = "pixart_sigma_512"
SEL = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/f2_selection.json"))
PIX = sorted([r for r in SEL["rows"] if r["pilot"] and r["generator"] == KEY], key=lambda r: r["rank_in_generator"])
assert len(PIX) == 60, len(PIX)
A1 = REC["pixart_attempt1"]
DIAG_IDS = [int(c) for c in A1["diagnostic_coco_ids"]]
HF_CACHE, DDIR = f"{BASE}/hf_cache", f"{BASE}/pixart_diag"
os.makedirs(HF_CACHE, exist_ok=True); os.makedirs(DDIR, exist_ok=True)
DIAG_STORE = f"{RUN_ID}/diagnostics/pixart_t5_fix"
m_ = fgen.MODELS[KEY]
DREP = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID, "dataset_modified": False,
        "purpose": "R3 recovery diagnostic: does keeping T5 'wo' in fp32 give finite embeddings and real images?",
        "model": {"repo": m_["repo"], "revision": m_["revision"], "aux_repo": m_["aux_repo"], "aux_revision": m_["aux_revision"],
                  "params": m_["params"]}, "versions": fgen.library_versions()}
paths, meas = {}, {}
with fgen.Meter("download") as md_:
    paths["main"], meas["download_main"] = fgen.download(KEY, HF_CACHE)
    paths["aux"], meas["download_aux"] = fgen.download(KEY, HF_CACHE, which="aux")
DREP["download"] = {**meas, "block": md_.res}
print("downloaded", md_.res)
''')
    nb.md(r"""
## D2. Prompt encoding: attempt-1 loader vs fixed loader (all 60 pilot prompts)
Expected: the attempt-1 loader gives non-finite embeddings for (about) the same 49 prompts that failed in attempt 1;
the fixed loader gives 0 non-finite embeddings. GPU memory is higher with the fix (about +2 GB for `wo` in fp32).
""")
    nb.code(r'''
EMB = {}
for mode, keep in (("attempt1_all_fp16", ()), ("fixed_wo_fp32", "auto")):
    b = fgen.PixArtBackend(paths, device="cuda", dtype=torch.float16); b.t5_keep_fp32 = keep
    with fgen.Meter(f"encode_{mode}") as me:
        e = b.encode([r["prompt"] for r in PIX])
    v = fgen.embedding_validity(e)
    DREP.setdefault("encode", {})[mode] = {"validity": v, "non_finite_coco_ids": sorted(PIX[i]["coco_id"] for i in v["non_finite_index"]),
                                           "measure": me.res, "t5_stream": b.load_info.get("t5_stream"),
                                           "text_encoder_precision": b.load_info.get("text_encoder_precision")}
    print(f"{mode:18s} non-finite {v['non_finite']}/60 | max|x| {v['max_abs_finite']} | VRAM peak {me.res.get('vram_alloc_peak_GB')} GB | RAM peak {me.res.get('rss_peak_GB')} GB")
    EMB[mode] = e; del b; fgen._free()
old_bad = set(DREP["encode"]["attempt1_all_fp16"]["non_finite_coco_ids"])
both_ok = [i for i in range(60) if PIX[i]["coco_id"] not in old_bad]
diff = [float((EMB["fixed_wo_fp32"][i]["prompt_embeds"].float() - EMB["attempt1_all_fp16"][i]["prompt_embeds"].float()).abs().max()) for i in both_ok]
DREP["cause_check"] = {
    "old_loader_nonfinite_equals_attempt1_nonfinite_outputs": old_bad == set(A1["nonfinite_output_coco_ids"]),
    "old_loader_nonfinite_n": len(old_bad), "attempt1_nonfinite_outputs_n": len(A1["nonfinite_output_coco_ids"]),
    "max_abs_embedding_difference_on_prompts_finite_in_both": round(max(diff), 4) if diff else None,
    "note": "attempt-1 noise images came from prompts whose old embeddings were finite; a large difference there shows those embeddings were corrupted too"}
print("cause check:", DREP["cause_check"])
''')
    nb.md("## D3. Three images with the fixed encoder (production code path) + VAE fp16/fp32 decode of the same latents")
    nb.code(r'''
b = fgen.PixArtBackend(paths, device="cuda", dtype=torch.float16)
with fgen.Meter("load_denoiser") as ml:
    b.load_denoiser()
DREP["load_denoiser"] = ml.res; DREP["precision_denoiser_vae"] = b.precision()
def to_u8(x):
    return ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy() if bool(torch.isfinite(x).all()) else None
def psnr(a, c):
    mse = float(np.mean((a.astype(np.float64) - c.astype(np.float64)) ** 2)); return round(float(10 * np.log10(255 ** 2 / mse)), 2) if mse > 0 else 99.0
RECS, IMGS = [], {}
for cid in DIAG_IDS:
    i = next(k for k, r in enumerate(PIX) if r["coco_id"] == cid); s = PIX[i]; emb = EMB["fixed_wo_fp32"][i]
    W, H, _ = fgen.generation_size(KEY, s["source_width"], s["source_height"])
    rec = {"coco_id": cid, "prompt": s["prompt"], "seed": s["seed"], "gen_size": [W, H], "attempt1": A1["diagnostic_coco_ids"][str(cid)]}
    t0 = time.time()
    try:
        img = b.generate(emb, W, H, s["seed"])                      # exactly the code path the regeneration will use
        rec["production"] = {"finite": True, "grey_std": round(float(img.astype(np.float32).mean(2).std()), 2), "seconds": round(time.time() - t0, 2)}
    except fgen.NonFiniteOutput as ex:
        img = None; rec["production"] = {"finite": False, "error": str(ex)}
    p_ = {k: v for k, v in b.cfg["params"].items() if k != "max_sequence_length"}; dt = b.pipe.transformer.dtype
    with torch.no_grad():
        lat = b.pipe(prompt=None, negative_prompt=None, width=W, height=H, generator=b._gen(s["seed"]), output_type="latent",
                     prompt_embeds=emb["prompt_embeds"].to("cuda", dt), prompt_attention_mask=emb["prompt_attention_mask"].to("cuda"),
                     negative_prompt_embeds=emb["negative_prompt_embeds"].to("cuda", dt),
                     negative_prompt_attention_mask=emb["negative_prompt_attention_mask"].to("cuda"), **p_).images
        vae = b.pipe.vae; sf = vae.config.scaling_factor; vdt = next(vae.parameters()).dtype
        d16 = vae.decode(lat.to(vdt) / sf).sample
        vae.to(torch.float32); d32 = vae.decode(lat.float() / sf).sample; vae.to(vdt)
    i16, i32 = to_u8(d16), to_u8(d32)
    rec["latents"] = {"finite": bool(torch.isfinite(lat).all()), "std": round(float(lat.float().std()), 4)}
    rec["vae"] = {"fp16_finite": i16 is not None, "fp32_finite": i32 is not None,
                  "fp16_vs_fp32_psnr_db": psnr(i16, i32) if i16 is not None and i32 is not None else None,
                  "production_vs_latent_path_fp16_psnr_db": psnr(img, i16) if img is not None and i16 is not None else None}
    src = fgen.fetch_source(s, f"{DDIR}/sources")
    IMGS[cid] = {"source": np.asarray(Image.open(src).convert("RGB")), "production": img, "vae_fp32": i32}
    for k, x in (("production", img), ("vae_fp16", i16), ("vae_fp32", i32)):
        if x is not None:
            Image.fromarray(x).save(f"{DDIR}/{cid}__{k}.png")
    RECS.append(rec); print(cid, rec["production"], rec["latents"], rec["vae"])
DREP["images"] = RECS
b.free(); del b; fgen._free()
''')
    nb.md("## D4. CLIP semantic QC, side-by-side sheet, verdict, upload")
    nb.code(r'''
from IPython.display import display
clip = fgen_checks.Clip(fgen.CLIP_REPO, fgen.CLIP_REVISION, device="cuda", cache_dir=HF_CACHE)
QCR = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc.json"))
NC = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc_null_captions.json", encoding="utf-8"))
null = clip.texts([r["caption"] for r in NC["rows"]])
ok = [r for r in RECS if IMGS[r["coco_id"]]["production"] is not None]
if ok:
    q = clip_qc.apply(clip.images([IMGS[r["coco_id"]]["production"] for r in ok]), clip.texts([r["prompt"] for r in ok]), null, QCR["alpha"], "diagnostic")
    for r, x in zip(ok, q):
        r["clip_qc"] = x
del clip; fgen._free()
rows_ = []
for r in RECS:
    t = IMGS[r["coco_id"]]; h = 256
    tiles = [t["source"]] + [x if x is not None else np.zeros((h, h, 3), np.uint8) for x in (t["production"], t["vae_fp32"])]
    rows_.append(np.concatenate([np.asarray(Image.fromarray(x).resize((int(x.shape[1] * h / x.shape[0]), h))) for x in tiles], 1))
wmax = max(x.shape[1] for x in rows_)
sheet = np.concatenate([np.pad(x, ((0, 0), (0, wmax - x.shape[1]), (0, 0)), constant_values=255) for x in rows_], 0)
Image.fromarray(sheet).save(f"{DDIR}/sheet.jpg", quality=92)
print("Each row: SOURCE PHOTO | GENERATED (production path) | same latents decoded by the VAE in fp32")
for r in RECS:
    print(f"  {r['coco_id']}: '{r['prompt']}' | CLIP QC p = {(r.get('clip_qc') or {}).get('clip_qc_p')} (alpha {QCR['alpha']})")
display(Image.open(f"{DDIR}/sheet.jpg"))
crit = {"all_60_embeddings_finite_with_fix": DREP["encode"]["fixed_wo_fp32"]["validity"]["non_finite"] == 0,
        "all_3_images_finite_and_not_uniform": all(r["production"].get("finite") and r["production"]["grey_std"] >= fgen.UNIFORM_STD_MIN for r in RECS),
        "all_3_images_pass_clip_qc": all((r.get("clip_qc") or {}).get("clip_qc_passed") is True for r in RECS)}
DREP.update(criteria=crit, verdict="PASS" if all(crit.values()) else "FAIL", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
            visual_check="pending: the user looks at sheet.jpg and runs cell V only if all 3 images clearly show their prompts")
if DREP["verdict"] == "FAIL":
    DREP["next"] = "STOP: do not regenerate. Investigate the VAE and the remaining model configuration (see the vae and latents fields)."
progress.atomic_write_json(f"{WORK}/reports/pixart_diagnostic.json", DREP)
up = [remote.put_verified(SINK, f"{WORK}/reports/pixart_diagnostic.json", f"{DIAG_STORE}/report.json")]
for f in sorted(os.listdir(DDIR)):
    if f.endswith((".png", ".jpg")):
        up.append(remote.put_verified(SINK, f"{DDIR}/{f}", f"{DIAG_STORE}/{f}"))
SYNC.now("diagnostic")
print("uploaded", len(up), "files to", DIAG_STORE)
print("criteria:", crit)
print("\nVERDICT:", DREP["verdict"], "- look at the sheet above, then go to cell V." if DREP["verdict"] == "PASS" else
      "- STOP. Do not regenerate PixArt; send me run3_validation/diagnostics/pixart_t5_fix.")
''')
    nb.md(r"""
## V. Your visual confirmation
Look at the sheet above. **Only if all three generated images clearly show what their prompt describes** (not noise,
not blank, not garbled), change `False` to `True` below and run this cell. Otherwise leave it and tell me.
""")
    nb.code(r'''
I_CONFIRM_THE_3_IMAGES_SHOW_THEIR_PROMPTS = False
if I_CONFIRM_THE_3_IMAGES_SHOW_THEIR_PROMPTS:
    assert DREP["verdict"] == "PASS", "the automatic verdict is FAIL: do not confirm"
    conf = {"confirmed": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "user (visual check of sheet.jpg)",
            "report_sha256": hashlib.sha256(open(f"{WORK}/reports/pixart_diagnostic.json", "rb").read()).hexdigest()}
    progress.atomic_write_json(f"{WORK}/reports/visual_confirmation.json", conf)
    print(remote.put_verified(SINK, f"{WORK}/reports/visual_confirmation.json", f"{DIAG_STORE}/visual_confirmation.json"))
    print("CONFIRMED. PixArt may now be regenerated by the GPU pilot notebook (after approval).")
else:
    print("Not confirmed: PixArt will NOT be regenerated.")
''')
    nb.write("Phase2_Run3_GPU_PixArt_Diagnostic.ipynb")


# =============================================================================================== FLUX diagnostic (R3-D25)
def diag_flux():
    nb = NB()
    nb.md(r"""
# AAWF Phase 2 run 3: FLUX.1-schnell diagnostic (R3-D25, GPU, free Colab T4)
**Diagnostic only: 3 images. It does not touch the pilot dataset, its batch records, its archives or `work_state_gpu`.**
Outputs go to `run3_validation/diagnostics/flux_vae_dtype_fix/` (and this notebook's own state file `work_state_flux_diag`).

In v9 all 60 FLUX images failed with `RuntimeError: Input type (c10::Half) and bias type (float) should be the same`:
the transformer computes in fp16, the VAE is fp32 on purpose, and diffusers' decode moved the latents to the VAE's device
but not its dtype. v10 casts the latents to the VAE dtype before decoding; nothing else changes.

| Step | What it does |
|---|---|
| S | Drive store, package check (+ all tests, including the R3-D25 regression tests) |
| T | Hugging Face token check for FLUX (never printed) |
| P0 | Attempt-1 evidence verified (nothing new is copied if it is already preserved) |
| D1 | Download FLUX.1-schnell (pinned commit); download size counted once per physical file and the old way (explains the 101 GB) |
| D2 | Encode the 3 prompts with the R3-D24 streamed T5; numerical validity |
| D3 | Production denoiser (NF4 transformer, fp16 compute, fp32 VAE). For each of the 3 images: the v9 decode path (expected to fail as in v9), the v10 production path, the pilot's own acceptance rules, and the VAE control (source photo through the FLUX VAE) |
| D4 | CLIP semantic QC (R3-D23, recorded), side-by-side sheet, verdict, upload |
| V | **Your visual confirmation** (only if the 3 images clearly show their prompts) |

FLUX is reset and regenerated later by the GPU pilot notebook **only** if: its v9 records are preserved, the verdict here
is PASS, you confirmed in cell V, and you approved R3-D25 for the v10 package.
""")
    nb.md("## 0. Runtime check and libraries (pinned versions)")
    nb.code(r'''
import os, shutil, subprocess, sys
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print("GPU:", r.stdout.strip() or "NONE - choose Runtime > Change runtime type > T4 GPU")
import psutil
print(f"RAM total {psutil.virtual_memory().total/1e9:.1f} GB | VM disk free {shutil.disk_usage('/content').free/1e9:.1f} GB")
!pip -q install "diffusers==0.42.1" "accelerate==1.15.0" "bitsandbytes==0.50.2" sentencepiece
''')
    nb.md("## S. Store, package, tests")
    setup(nb, "work_state_flux_diag")
    nb.md("## T. Hugging Face token (FLUX is gated)")
    nb.code(r'''
from google.colab import userdata
try:
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception as e:
    HF_TOKEN = None
    print("HF_TOKEN secret not available:", type(e).__name__)
from huggingface_hub import HfApi
from ai_detection_module.data import fgen
KEY = "flux1_schnell"
m_ = fgen.MODELS[KEY]
HfApi(token=HF_TOKEN).get_paths_info(m_["repo"], ["model_index.json"], revision=m_["revision"])
print("FLUX access: ok | token present:", bool(HF_TOKEN), "(value not shown)")
''')
    nb.md("## P0. Attempt-1 evidence (verified; nothing changes if already preserved)")
    nb.code(PRESERVE)
    nb.md("## D1. Settings and FLUX download (pinned commit)")
    nb.code(r'''
import collections, numpy as np, torch
from PIL import Image
from ai_detection_module.data import fgen_checks, clip_qc
SEL = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/f2_selection.json"))
FL = sorted([r for r in SEL["rows"] if r["pilot"] and r["generator"] == KEY], key=lambda r: r["rank_in_generator"])
assert len(FL) == 60, len(FL)
DIAG = FL[:3]                       # the first 3 FLUX pilot rows: the pilot's own prompts, seeds and sizes
HF_CACHE, DDIR = f"{BASE}/hf_cache", f"{BASE}/flux_diag"
os.makedirs(HF_CACHE, exist_ok=True); os.makedirs(DDIR, exist_ok=True)
DIAG_STORE = f"{RUN_ID}/diagnostics/flux_vae_dtype_fix"
VERSIONS = fgen.library_versions()
DREP = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID, "dataset_modified": False, "decision": "R3-D25",
        "purpose": "Does casting the latents to the fp32 VAE's dtype give valid FLUX images with the unchanged production configuration?",
        "model": {"repo": m_["repo"], "revision": m_["revision"], "params": m_["params"], "quantization": m_["quantize_transformer"]},
        "rows": [{k: r[k] for k in ("coco_id", "split", "seed", "prompt", "source_width", "source_height", "rank_in_generator")} for r in DIAG],
        "versions": VERSIONS, "package_sha256": hashlib.sha256(open(PKG_ZIP, "rb").read()).hexdigest()}
paths = {}
with fgen.hf_token_env(HF_TOKEN):
    with fgen.Meter("download") as md_:
        paths["main"], dl = fgen.download(KEY, HF_CACHE, token=HF_TOKEN)
DREP["download"] = {**dl, "block": md_.res,
                    "cache_bytes_physical": fgen.dir_bytes(HF_CACHE),
                    "cache_bytes_counted_like_v9": fgen.dir_bytes(HF_CACHE, follow_symlinks=True),
                    "note": "v9 followed symlinks (blob store + repo blob link + snapshot link): about 3x the physical size"}
print("downloaded:", {k: DREP["download"].get(k) for k in ("bytes_downloaded", "local_bytes", "cache_bytes_physical", "cache_bytes_counted_like_v9", "seconds")})
''')
    nb.md("## D2. Encode the 3 prompts (R3-D24 streamed T5, fp16 with `wo` in fp32)")
    nb.code(r'''
b = fgen.FluxBackend(paths, device="cuda", dtype=torch.float16)
with fgen.Meter("encode") as me:
    EMB = b.encode([r["prompt"] for r in DIAG])
DREP["encode"] = {"validity": fgen.embedding_validity(EMB), "measure": me.res, "t5_route": b.load_info.get("t5_route"),
                  "t5_stream": b.load_info.get("t5_stream"), "text_encoder_precision": b.load_info.get("text_encoder_precision")}
print("encode:", DREP["encode"]["validity"], "| route", DREP["encode"]["t5_route"],
      f"| RAM peak {me.res.get('rss_peak_GB')} GB | VRAM peak {me.res.get('vram_alloc_peak_GB')} GB")
''')
    nb.md(r"""
## D3. Production denoiser; v9 decode path vs v10; the pilot's acceptance rules; VAE control
Expected: the v9 path fails with the v9 error for every image (this confirms the cause on the real model); the v10 path gives
finite, non-uniform images that the pilot's own rules accept; the VAE control round trip is finite and close to its source.
""")
    nb.code(r'''
with fgen.Meter("load_denoiser") as ml:
    b.load_denoiser()
DREP["load_denoiser"] = {**ml.res, **{k: b.load_info.get(k) for k in ("nf4_linear_layers", "transformer_quantization", "vae_decode")}}
DREP["precision"] = b.precision()
print("denoiser:", DREP["load_denoiser"]); print("precision:", {k: (v or {}).get("param_dtypes") if isinstance(v, dict) else v
                                                              for k, v in DREP["precision"].items() if k in ("transformer", "vae")})
def psnr(a, c):
    mse = float(np.mean((a.astype(np.float64) - c.astype(np.float64)) ** 2)); return round(float(10 * np.log10(255 ** 2 / mse)), 2) if mse > 0 else 99.0
RECS, IMGS = [], {}
P_ = dict(b.cfg["params"])
for s, emb in zip(DIAG, EMB):
    cid = s["coco_id"]
    W, H, scale = fgen.generation_size(KEY, s["source_width"], s["source_height"])
    rec = {"coco_id": cid, "split": s["split"], "prompt": s["prompt"], "seed": s["seed"], "gen_size": [W, H]}
    try:                                                         # v9 path: the pipeline's own decode (expected to fail)
        with torch.no_grad():
            b.pipe(prompt=None, width=W, height=H, generator=b._gen(s["seed"]), output_type="np",
                   prompt_embeds=emb["prompt_embeds"].to("cuda", b.dtype), pooled_prompt_embeds=emb["pooled_prompt_embeds"].to("cuda", b.dtype), **P_)
        rec["v9_path"] = "no error"
    except RuntimeError as ex:
        rec["v9_path"] = f"RuntimeError: {str(ex)[:200]}"
    fgen._free()
    t0 = time.time()
    try:                                                         # v10 production path (exactly what the pilot will run)
        with torch.no_grad():
            img = b.generate(emb, W, H, s["seed"])
        rec["production"] = {"finite": True, "grey_std": round(float(img.astype(np.float32).mean(2).std()), 2), "seconds": round(time.time() - t0, 2)}
    except fgen.NonFiniteOutput as ex:
        img = None; rec["production"] = {"finite": False, "error": str(ex)}
    src = fgen.fetch_source(s, f"{DDIR}/sources")
    rgb = np.asarray(Image.open(src).convert("RGB"))
    if img is not None:                                          # the pilot's own acceptance rules, written to the diagnostic folder only
        res, why = fgen.make_rows(s, img, src, f"{DDIR}/rows", f"{DDIR}/rows",
                                  {"W": W, "H": H, "scale": scale, "dtype": "float16", "seconds": rec["production"]["seconds"]}, VERSIONS)
        rec["pilot_rules"] = {"accepted": res is not None, "reject": why}
    y = b.vae_roundtrip(rgb)                                     # VAE control: the source photo through the FLUX VAE
    rec["vae_control"] = {"psnr_db_vs_source": psnr(rgb, y), "grey_std": round(float(y.astype(np.float32).mean(2).std()), 2),
                          "same_size": y.shape == rgb.shape}
    IMGS[cid] = {"source": rgb, "production": img, "vae_control": y}
    for k, x in (("production", img), ("vae_control", y)):
        if x is not None:
            Image.fromarray(x).save(f"{DDIR}/{cid}__{k}.png")
    RECS.append(rec)
    print(cid, "| v9 path:", rec["v9_path"][:90], "| v10:", rec["production"], "| pilot rules:", rec.get("pilot_rules"), "| VAE control:", rec["vae_control"])
DREP["images"] = RECS
DREP["precision_after"] = {k: v for k, v in b.precision().items() if k == "vae"}
b.free(); del b; fgen._free()
''')
    nb.md("## D4. CLIP semantic QC (R3-D23, recorded), side-by-side sheet, verdict, upload")
    nb.code(r'''
from IPython.display import display
clip = fgen_checks.Clip(fgen.CLIP_REPO, fgen.CLIP_REVISION, device="cuda", cache_dir=HF_CACHE)
QCR = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc.json"))
NC = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/clip_qc_null_captions.json", encoding="utf-8"))
null = clip.texts([r["caption"] for r in NC["rows"]])
ok = [r for r in RECS if IMGS[r["coco_id"]]["production"] is not None]
if ok:
    q = clip_qc.apply(clip.images([IMGS[r["coco_id"]]["production"] for r in ok]), clip.texts([r["prompt"] for r in ok]), null, QCR["alpha"], "diagnostic")
    for r, x in zip(ok, q):
        r["clip_qc"] = x
del clip; fgen._free()
rows_ = []
for r in RECS:
    t = IMGS[r["coco_id"]]; h = 256
    tiles = [t["source"]] + [x if x is not None else np.zeros((h, h, 3), np.uint8) for x in (t["production"], t["vae_control"])]
    rows_.append(np.concatenate([np.asarray(Image.fromarray(x).resize((int(x.shape[1] * h / x.shape[0]), h))) for x in tiles], 1))
wmax = max(x.shape[1] for x in rows_)
sheet = np.concatenate([np.pad(x, ((0, 0), (0, wmax - x.shape[1]), (0, 0)), constant_values=255) for x in rows_], 0)
Image.fromarray(sheet).save(f"{DDIR}/sheet.jpg", quality=92)
print("Each row: SOURCE PHOTO | GENERATED BY FLUX (v10 production path) | VAE CONTROL (source photo through the FLUX VAE)")
for r in RECS:
    print(f"  {r['coco_id']}: '{r['prompt']}' | CLIP QC p = {(r.get('clip_qc') or {}).get('clip_qc_p')} (alpha {QCR['alpha']})")
display(Image.open(f"{DDIR}/sheet.jpg"))
crit = {"3_prompt_embeddings_finite": DREP["encode"]["validity"]["non_finite"] == 0,
        "v9_decode_error_reproduced_for_all_3": all(r["v9_path"].startswith("RuntimeError") and "should be the same" in r["v9_path"] for r in RECS),
        "vae_is_float32": set(((DREP["precision"].get("vae") or {}).get("param_dtypes") or {"?": 1})) == {"Parameter:float32"},
        "3_images_finite_and_not_uniform": all(r["production"].get("finite") and r["production"]["grey_std"] >= fgen.UNIFORM_STD_MIN for r in RECS),
        "3_images_accepted_by_pilot_rules": all((r.get("pilot_rules") or {}).get("accepted") for r in RECS),
        "3_vae_controls_sane_psnr_ge_20db": all(r["vae_control"]["same_size"] and r["vae_control"]["psnr_db_vs_source"] >= 20 for r in RECS),
        "3_images_pass_clip_qc": all((r.get("clip_qc") or {}).get("clip_qc_passed") is True for r in RECS)}
DREP.update(criteria=crit, verdict="PASS" if all(crit.values()) else "FAIL", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
            visual_check="pending: the user looks at sheet.jpg and runs cell V only if all 3 images clearly show their prompts",
            note="the 20 dB VAE-control bound is a diagnostic sanity check only (not an experimental threshold)")
if DREP["verdict"] == "FAIL":
    DREP["next"] = "STOP: do not reset or regenerate FLUX. Send the report; see the failed criteria."
progress.atomic_write_json(f"{WORK}/reports/flux_diagnostic.json", DREP)
up = [remote.put_verified(SINK, f"{WORK}/reports/flux_diagnostic.json", f"{DIAG_STORE}/report.json")]
for f in sorted(os.listdir(DDIR)):
    if f.endswith((".png", ".jpg")):
        up.append(remote.put_verified(SINK, f"{DDIR}/{f}", f"{DIAG_STORE}/{f}"))
SYNC.now("flux diagnostic")
print("uploaded", len(up), "files to", DIAG_STORE)
print("criteria:", crit)
print("\nVERDICT:", DREP["verdict"], "- look at the sheet above, then go to cell V." if DREP["verdict"] == "PASS" else
      "- STOP. Do not reset or regenerate FLUX; send me this output.")
''')
    nb.md(r"""
## V. Your visual confirmation
Look at the sheet above. **Only if all three FLUX images clearly show what their prompt describes** (not noise, not blank,
not garbled), change `False` to `True` below and run this cell. Otherwise leave it and tell me.
""")
    nb.code(r'''
I_CONFIRM_THE_3_IMAGES_SHOW_THEIR_PROMPTS = False
if I_CONFIRM_THE_3_IMAGES_SHOW_THEIR_PROMPTS:
    assert DREP["verdict"] == "PASS", "the automatic verdict is FAIL: do not confirm"
    conf = {"confirmed": True, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "user (visual check of sheet.jpg)",
            "report_sha256": hashlib.sha256(open(f"{WORK}/reports/flux_diagnostic.json", "rb").read()).hexdigest()}
    progress.atomic_write_json(f"{WORK}/reports/flux_visual_confirmation.json", conf)
    print(remote.put_verified(SINK, f"{WORK}/reports/flux_visual_confirmation.json", f"{DIAG_STORE}/visual_confirmation.json"))
    print("CONFIRMED. FLUX may be reset and regenerated by the GPU pilot notebook once R3-D25 is approved for v10.")
else:
    print("Not confirmed: FLUX will NOT be reset or regenerated.")
''')
    nb.write("Phase2_Run3_GPU_FLUX_Diagnostic.ipynb")


if __name__ == "__main__":
    gpu()
    cpu()
    diag()
    diag_flux()
