"""Generates colab/Phase2_Data_Infrastructure.ipynb (v6). Edit cells here, then run this file.

    .venv\\Scripts\\python.exe tools\\build_phase2_notebook.py
"""
import json
import pathlib

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# AAWF Phase 2: data infrastructure and verification (Colab, v6)

**No model training happens in this notebook.**

| Stage | What it does |
|---|---|
| S | Storage: choose a persistent store (Drive mount, Drive API, private Hugging Face repo, or browser download) and a run id. Restore after a reset |
| A-C | TGIF pilot: fetch, pair and validate, a recorded reason for every reject |
| D | Matched non-AI edits; **D2:** a separately recorded fallback set for the copy-move failures |
| E-F | OpenSDI scan and analysis (identity, balance, formats, overlap, partial edit type) |
| FB | **Class F builder:** OpenSDI_train `entire/sd15` fakes + their COCO source photos, held-out ids removed, source checks |
| H | Shortcut analysis (metadata + pixel probe; F gate on the `matched` and `canonical` policies) |
| I | LaMa reference check + diagnosis (always saved). LaMa edits only if the check passes |
| J | Leakage checks |
| K | Decisions D1/D3, frozen-test guard, comparison with run 1, report and manifest |
| L | Dataset archives, verified upload, storage summary |

Work files live on the VM (`/content/aawf_work/<RUN_ID>`) and are mirrored to the persistent store after every stage and at least every 10 minutes.
After a runtime reset: **Runtime > Run all** with the same `RUN_ID`. State and datasets are restored and finished units are skipped.
""")

md("## 0. Resources check")
code(r"""
import os, sys, shutil, platform, time, json
try:
    import psutil
    vm = psutil.virtual_memory()
    print(f"RAM total {vm.total/1e9:.1f} GB, available {vm.available/1e9:.1f} GB")
except ImportError:
    print("psutil not available")
du = shutil.disk_usage("/content" if os.path.isdir("/content") else ".")
print(f"VM disk free {du.free/1e9:.1f} GB | python {platform.python_version()}")
IN_COLAB = "google.colab" in sys.modules or os.path.isdir("/content")
print("in Colab:", IN_COLAB)
""")

md("## 1. Dependencies (only what Colab lacks)")
code(r"""
!pip -q install onnxruntime
import importlib
for m in ["numpy", "cv2", "PIL", "sklearn", "pyarrow", "huggingface_hub", "requests", "onnxruntime"]:
    print(f"{m:16s}", importlib.import_module(m).__version__)
""")

md(r"""
## S. Persistent store and run id  (edit the two settings, then run)
`STORE` options:
* `"drive_mount"`: Google Drive mounted at `/content/drive` (store folder `MyDrive/AAWF/phase2_store`).
* `"drive_api"`: Google Drive through the REST API (`google.colab.auth`). Use it when mounting fails with
  *credential propagation was unsuccessful*; it uses a different sign-in path. Store folder: `MyDrive/AAWF_phase2_store`.
* `"hf"`: a **private** Hugging Face dataset repo. Needs a write token saved in Colab **Secrets** (key icon) as `HF_TOKEN`
  and `HF_REPO = "<your-hf-username>/aawf-phase2-store"`. No Google sign-in is involved.
* `"download"`: no automatic persistence. Stage L downloads a zip; to resume, upload that zip as `/content/aawf_export.zip`.

`RUN_ID`: a **new** id gives a clean reproducibility run. The **same** id resumes that run after a reset.
""")
code(r"""
STORE = "drive_mount"          # "drive_mount" | "drive_api" | "hf" | "download"
RUN_ID = "run2_clean"          # new id = clean run; same id = resume after a reset
HF_REPO = ""                   # only for STORE = "hf", e.g. "your-hf-username/aawf-phase2-store"

WORK = f"/content/aawf_work/{RUN_ID}"          # VM disk; mirrored to the store
RAW = "/content/aawf_data"                       # VM disk; re-fetchable raw data
OUTBOX = "/content/aawf_outbox"                  # local copies of dataset archives
os.makedirs(WORK, exist_ok=True); os.makedirs(RAW, exist_ok=True); os.makedirs(OUTBOX, exist_ok=True)

def _mount_drive():
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as e:
        print("drive.mount failed:", repr(e))
    return os.path.ismount("/content/drive") and os.path.isdir("/content/drive/MyDrive")

STORE_INFO = {"store": STORE, "run_id": RUN_ID}
if STORE == "drive_mount":
    if IN_COLAB and not _mount_drive():
        raise RuntimeError("Google Drive is not mounted. See docs/PHASE2_COLAB_GUIDE.md section 'Drive sign-in problems', "
                           "or set STORE = 'drive_api' or 'hf' and run this cell again.")
    STORE_ROOT = "/content/drive/MyDrive/AAWF/phase2_store" if IN_COLAB else os.path.abspath("phase2_store")
elif STORE == "drive_api":
    from google.colab import auth
    auth.authenticate_user()
elif STORE == "hf":
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        HF_TOKEN = os.environ.get("HF_TOKEN")
    assert HF_TOKEN and HF_REPO, "set HF_REPO and save a write token as Colab secret HF_TOKEN"
elif STORE == "download":
    if os.path.exists("/content/aawf_export.zip") and not os.path.isdir("/content/aawf_export"):
        shutil.unpack_archive("/content/aawf_export.zip", "/content/aawf_export")
        print("unpacked /content/aawf_export.zip for restore")
else:
    raise ValueError(STORE)

# package: uploaded to /content via the Files pane (preferred), or from the mounted Drive.
# Every candidate is checked for PACKAGE_INFO.json with the version this notebook needs, so a stale zip
# (e.g. the run-1 package still in MyDrive/AAWF, or a Drive duplicate "aawf_colab_package (1).zip") is never used.
import glob, zipfile, subprocess, hashlib
PACKAGE_VERSION = "phase2_v6"
def _pkg_info(p):
    try:
        with zipfile.ZipFile(p) as z:
            return json.loads(z.read("ai_detection_module/PACKAGE_INFO.json"))
    except Exception:
        return None
_cands = (sorted(glob.glob("/content/aawf_colab_package*.zip"), key=os.path.getmtime, reverse=True)
          + sorted(glob.glob("/content/drive/MyDrive/AAWF/aawf_colab_package*.zip"), key=os.path.getmtime, reverse=True))
PKG_ZIP, PKG_INFO = None, None
for _p in _cands:
    _i = _pkg_info(_p)
    _v = (_i or {}).get("package_version", "none (pre-v6 package)")
    print(f"package candidate: {_p} | version {_v} | built {(_i or {}).get('built_utc')}")
    if PKG_ZIP is None and _i and _i.get("package_version") == PACKAGE_VERSION:
        PKG_ZIP, PKG_INFO = _p, _i
assert PKG_ZIP, (f"no {PACKAGE_VERSION} package found (candidates listed above). Upload the NEW dist/aawf_colab_package.zip "
                 "to /content with the Files pane, or replace the old file in MyDrive/AAWF/ (delete the old one first: "
                 "Drive keeps duplicates with the same name).")
print("using package:", PKG_ZIP, "| sha256", hashlib.sha256(open(PKG_ZIP, "rb").read()).hexdigest(),
      "| expected tests", PKG_INFO["expected_phase2_tests"])
CODE_DIR = "/content/code"
shutil.rmtree(f"{CODE_DIR}/ai_detection_module", ignore_errors=True); os.makedirs(CODE_DIR, exist_ok=True)
with zipfile.ZipFile(PKG_ZIP) as z:
    z.extractall(CODE_DIR)
sys.path.insert(0, CODE_DIR)
for k in [k for k in sys.modules if k.startswith("ai_detection_module")]:
    del sys.modules[k]
r = subprocess.run([sys.executable, "-m", "ai_detection_module.tests_phase2"], cwd=CODE_DIR, capture_output=True, text=True)
print(r.stdout[-900:], r.stderr[-1500:])
assert r.returncode == 0, "Phase-2 tests failed: fix before continuing"
_n = PKG_INFO["expected_phase2_tests"]
assert f"{_n}/{_n} passed" in r.stdout, f"expected {_n}/{_n} Phase-2 tests: the package or test file is not the expected one"
_bad = [f for f, h in PKG_INFO["files"].items()
        if hashlib.sha256(open(os.path.join(CODE_DIR, f), "rb").read()).hexdigest() != h]
assert not _bad, f"extracted files do not match PACKAGE_INFO checksums: {_bad}"
print(f"package {PKG_INFO['package_version']}: {len(PKG_INFO['files'])} files checksum-verified, {_n}/{_n} tests passed")

from ai_detection_module.data import remote, backup, progress
if STORE == "drive_mount":
    SINK = remote.LocalSink(STORE_ROOT)
elif STORE == "drive_api":
    SINK = remote.DriveAPISink("AAWF_phase2_store")
elif STORE == "hf":
    SINK = remote.HFSink(HF_REPO, token=HF_TOKEN)
else:
    SINK = remote.DownloadSink("/content/aawf_export")
PERSISTENT = STORE != "download"
# write test: a small file must round-trip through the store with a matching checksum
_t = f"{OUTBOX}/.store_probe.txt"; open(_t, "w").write(f"probe {time.time()}")
print("store write test:", remote.put_verified(SINK, _t, f"{RUN_ID}/.store_probe.txt"))
SYNC = remote.WorkSync(SINK, WORK, RUN_ID, min_interval=600)
print(SYNC.restore())
print(f"STORE: {SINK.kind} | RUN_ID: {RUN_ID} | persistent: {PERSISTENT}")
""")

md(r"""
## Settings, decisions, restore of datasets
The pilot is unchanged from run 1. This is required for the reproducibility comparison and for the frozen test split.
""")
code(r"""
TGIF_ROOT, DERIVED, REVIEW = f"{RAW}/tgif", f"{RAW}/tgif_derived", f"{RAW}/reviews"
FCLASS_DIR = f"{RAW}/fclass"
PILOT = {   # split -> edited folder -> categories (None = first category in the archive)
    "training":   {"sd2-sp": ["toaster", "bottle"], "sd2-fr": ["cat"], "ps-sp": ["fork"], "sdxl-fr": ["wine glass"]},
    "testing":    {"sd2-sp": ["elephant"], "sd2-fr": ["airplane"], "ps-sp": ["stop sign"], "sdxl-fr": ["stop sign"]},
    "validation": {"sd2-sp": None, "sd2-fr": None, "ps-sp": None, "sdxl-fr": None},
}
MAX_FILES_PER_UNIT = None          # e.g. 20 for a quick smoke run (the run-1 comparison then reports differences)
OPENSDI_SCAN_IMAGES_ROW_GROUPS = 3
F_PAIRS = 3000                     # class F: fake + same-source real pairs (about 70/15/15 by photo id)
F_COCO_CHECK = 40                  # reals compared with images.cocodataset.org
PROBE_PER_CLASS = 150
RUN_LAMA, LAMA_N = True, 40        # edits are produced only if the reference check passes
BUILD_NONAI_FALLBACK = True        # D2: separate, recorded fallback set
SEED = 0
from ai_detection_module.data import (tgif_fetch, tgif, nonai_build, registry, shortcuts, opensdi, probe, lama,
                                      loader, fclass, policy)
from ai_detection_module import labels as L, phase2_metrics as M
import collections, re, numpy as np
PR = progress.Progress(WORK)
TIMES_P = f"{WORK}/stage_times.json"
TIMES = json.load(open(TIMES_P)) if os.path.exists(TIMES_P) else {}
def stage_time(name, t0):
    TIMES[name] = TIMES.get(name, 0) + round(time.time() - t0, 1)
    progress.atomic_write_json(TIMES_P, TIMES)
def stage_end(name, t0):
    stage_time(name, t0); SYNC.now(name)
RES = json.load(open(f"{CODE_DIR}/ai_detection_module/data/resources/external_ids.json"))
DECISIONS = policy.load("decisions.json")
print("decisions:", {k: v if isinstance(v, str) else v.get("decision") for k, v in DECISIONS.items() if k != "recorded"})
ARCHIVES = {"tgif_derived_nonai": f"{DERIVED}/nonai", "tgif_derived_fallback": f"{DERIVED}/fallback",
            "tgif_derived_lama": f"{DERIVED}/lama", "tgif_derived_change": f"{DERIVED}/change",
            "fclass": FCLASS_DIR, "reviews": REVIEW}
def backup_dataset(name):
    src = ARCHIVES[name]
    man = backup.archive_dir(src, OUTBOX, name)
    if not (man.get("n_files") or man.get("files")):
        return {"name": name, "skipped": "empty"}
    cs = SINK.checksum(f"{RUN_ID}/datasets/{name}.tar")
    tar = f"{OUTBOX}/{name}.tar"
    if cs and cs[1] == remote.local_digest(tar, cs[0]):
        return {"name": name, "remote": "already up to date", "n_files": man.get("n_files")}
    recs = remote.push_archive(SINK, tar, f"{OUTBOX}/{name}.manifest.json", RUN_ID, name)
    return {"name": name, "n_files": man.get("n_files"), "uploaded": recs}
for name, target in ARCHIVES.items():
    if not os.path.isdir(target) and remote.pull_archive(SINK, RUN_ID, name, OUTBOX):
        print(f"restored {backup.restore_archive(OUTBOX, name, target)} files of {name}")
def _missing(rows):
    return sum(1 for r in rows if r.get("image_path") and not os.path.exists(os.path.join(RAW, r["image_path"])))
for stage in ("nonai", "nonai_fallback", "lama", "fclass"):
    units = [u["unit"][1:] for u in PR.info(stage)]
    miss = _missing(PR.gather(stage, "rows")) if units else 0
    if miss:
        for u in units:
            PR.forget(stage, u, f"{miss} output images missing on the VM and no backup archive")
        print(f"{stage}: {miss} images missing and not in a backup -> will be recomputed")
print("work:", WORK, "| units done so far:", len(PR._done))
""")

md("## A. Fetch the TGIF pilot subset (streaming, category-limited)")
code(r"""
t0 = time.time()
for split in PILOT:
    if not tgif_fetch.categories_in(TGIF_ROOT, "masks", split):
        tgif_fetch.fetch(TGIF_ROOT, "masks", split)
for split, folders in PILOT.items():
    for folder, cats in folders.items():
        have = set(tgif_fetch.categories_in(TGIF_ROOT, folder, split))
        if cats is None:
            if not have:
                tgif_fetch.fetch(TGIF_ROOT, folder, split, first_n_categories=1)
        elif set(cats) - have:
            tgif_fetch.fetch(TGIF_ROOT, folder, split, categories=sorted(set(cats) - have))
    need = set()
    for folder in folders:
        need |= set(tgif_fetch.categories_in(TGIF_ROOT, folder, split))
    missing = sorted(need - set(tgif_fetch.categories_in(TGIF_ROOT, "orig", split)))
    if missing:
        tgif_fetch.fetch(TGIF_ROOT, "orig", split, categories=missing)
stage_time("A_fetch", t0)
for split in PILOT:
    print(split, {f: tgif_fetch.categories_in(TGIF_ROOT, f, split) for f in ["orig", "sd2-sp", "sd2-fr", "ps-sp", "sdxl-fr"]})
""")

md(r"""
## B. Pair, validate, record rejects (one unit = split × category)
Rules are unchanged from run 1: spliced AUC ≥ 0.95 and ≥ 90 % identical; regenerated AUC ≥ 0.65 and ≤ 50 % identical; shift-corrected
best AUC ≥ 0.85 with no better different-region mask. Rejects stay quarantined (decision D3).
""")
code(r"""
t0 = time.time()
for split in PILOT:
    cats = sorted({c for f in PILOT[split] for c in tgif_fetch.categories_in(TGIF_ROOT, f, split)})
    for cat in cats:
        if PR.done("pair", (split, cat)):
            continue
        u0 = time.time()
        rows, rej = tgif.build_unit(TGIF_ROOT, split, cat, DERIVED, review_dir=REVIEW, max_files=MAX_FILES_PER_UNIT)
        PR.complete("pair", (split, cat), {"rows": rows, "rejects": rej},
                    {"valid_P": sum(r["image_class"] == "P" for r in rows), "rejected": len(rej), "seconds": round(time.time() - u0, 1)})
        print(f"{split}/{cat}: valid P {sum(r['image_class'] == 'P' for r in rows)}, rejected {len(rej)}  ({time.time() - u0:.0f} s)")
        SYNC.maybe("pair")
if os.path.isdir(REVIEW):
    shutil.copytree(REVIEW, f"{WORK}/reviews", dirs_exist_ok=True)
ROWS, REJ = PR.gather("pair", "rows"), PR.gather("pair", "rejects")
print("rows:", len(ROWS), "| rejects:", len(REJ))
stage_end("B_pair_validate", t0)
""")

md("## C. Rejected pairs: reasons and investigation (all stay quarantined)")
code(r"""
def criterion(r):
    return re.sub(r"[\d.]+", "#", r.get("reject_reason") or r.get("pairing_note") or "")
for k, v in sorted(collections.Counter((r["split"], r.get("reject_stage"), r["variant"], criterion(r)) for r in REJ).items()):
    print(f"  {v:4d}  {k}")
print("verdicts:", dict(collections.Counter((r.get("diagnostics") or {}).get("verdict") for r in REJ)))
print("accepted via shift correction:", dict(collections.Counter((r["split"], r["variant"]) for r in ROWS if r.get("validation_path") == "shift_corrected")))
LAPTOP16 = set(RES.get("laptop_pilot_test_rejects_16", []))
cur = {r["sample_id"]: r for r in ROWS + REJ}
print("laptop-pilot rejects:", dict(collections.Counter((cur[s]["variant"], cur[s]["pairing_status"], cur[s].get("validation_path")) for s in LAPTOP16 & set(cur))))
progress.atomic_write_jsonl(f"{WORK}/manifests/rejects_all.jsonl", REJ)
""")

md(r"""
## D. Matched non-AI edits + D2 fallback set
The original N set is unchanged: one per (original, mask, size); copy-move failures are kept as failure records.
**D2:** for each failure, one fallback edit is made with a deterministic second method. It is stored separately
(`tgif_derived/fallback/`, stage `nonai_fallback`) with `fallback_set`, `method_fallback_from` and a copy of the failure record.
""")
code(r"""
t0 = time.time()
ROWS, _ = registry.dedupe_authentic(ROWS)
for split in PILOT:
    if PR.done("nonai", (split,)):
        continue
    P = [r for r in ROWS if r["split"] == split and r["image_class"] == "P"]
    n, f, tm = nonai_build.build_nonai(P, RAW, DERIVED)
    PR.complete("nonai", (split,), {"rows": n, "rejects": f},
                {"made": len(n), "failed": len(f), "sec_median": {k: round(float(sorted(v)[len(v) // 2]), 3) for k, v in tm.items()}})
    print(split, "non-AI made", len(n), "failed", len(f), collections.Counter(r["method"] for r in n))
NROWS, NFAIL = PR.gather("nonai", "rows"), PR.gather("nonai", "rejects")
print("non-AI failures by reason:", collections.Counter(re.sub(r"[\d.]+", "#", x["reason"]) for x in NFAIL))
if BUILD_NONAI_FALLBACK and not PR.done("nonai_fallback", ("all",)):
    fb, fbf = policy.build_nonai_fallback(NFAIL, [r for r in ROWS if r["image_class"] == "P"], RAW, DERIVED)
    PR.complete("nonai_fallback", ("all",), {"rows": fb, "rejects": fbf}, {"made": len(fb), "failed": len(fbf)})
FBROWS, FBFAIL = PR.gather("nonai_fallback", "rows"), PR.gather("nonai_fallback", "rejects")
print("D2 fallback set:", len(FBROWS), "made,", len(FBFAIL), "failed;", dict(collections.Counter(r["method"] for r in FBROWS)))
print("backup:", backup_dataset("tgif_derived_nonai"), backup_dataset("tgif_derived_fallback"))
stage_end("D_nonai", t0)
""")

md("## E. OpenSDI scan (train 70 + test 52 shards; one shard = one resumable unit)")
code(r"""
t0 = time.time()
fs = opensdi._fs()
for split, repo in opensdi.REPOS.items():
    files = opensdi.shard_files(repo)
    for i, f in enumerate(files):
        if PR.done("opensdi_scan", (split, f)):
            continue
        u0 = time.time()
        keys = opensdi.scan_shard(repo, f, read_images=False, fs=fs)
        hdr = opensdi.scan_shard(repo, f, read_images=True, max_row_groups=OPENSDI_SCAN_IMAGES_ROW_GROUPS, fs=fs)
        PR.complete("opensdi_scan", (split, f), {"rows": keys, "headers": hdr}, {"rows": len(keys), "seconds": round(time.time() - u0, 1)})
        print(f"\r{split} {i + 1}/{len(files)} {f} rows={len(keys)} ({time.time() - u0:.0f} s)", end="", flush=True)
        SYNC.maybe("opensdi_scan")
    print()
stage_end("E_opensdi_scan", t0)
""")

md("## F. OpenSDI analysis: identity, balance, formats, dimensions, overlap, partial edit type")
code(r"""
KEYS = [{**k, **opensdi.parse_key(k["key"])} for k in PR.gather("opensdi_scan", "rows")]
HDR = [{**k, **opensdi.parse_key(k["key"])} for k in PR.gather("opensdi_scan", "headers")]
ext = {"tgif_" + s: {f"coco:{int(i)}" for i in v} for s, v in RES["tgif_coco_ids"].items()}
ext["cocoglide"] = {f"coco:{int(i)}" for i in RES["cocoglide_coco_ids"]}
ext["susy_sample"] = {f"coco:{int(i)}" for i in RES["susy_sample_coco_ids"]}
ID_REP = opensdi.analyze(KEYS, ext); HDR_REP = opensdi.analyze(HDR, ext)
IDX = policy.load("opensdi_entire_index.json")
scan_test_entire = {k["num"] for k in KEYS if k["repo"].endswith("_test") and k["type"] == "entire"}
ID_REP["packaged_index_matches_scan"] = scan_test_entire == set(IDX["test_entire_ids"])
OPENSDI_REPORT = {"rows_scanned": len(KEYS), "header_rows": len(HDR), "identity_and_overlap": ID_REP,
                  "formats": HDR_REP["formats"], "dimensions": HDR_REP["dimensions"], "masks": HDR_REP["masks"]}
progress.atomic_write_json(f"{WORK}/reports/opensdi_report.json", OPENSDI_REPORT)
for k in ["counts", "fake_real_shared_ids", "train_test_shared_ids_any_class", "duplicate_keys", "packaged_index_matches_scan"]:
    print(k, json.dumps(ID_REP[k])[:1200])
# partial edit type on id-matched fake/real pairs (measured, not assumed)
shared = {}
for split, repo in opensdi.REPOS.items():
    fk = {k["num"] for k in KEYS if k["repo"] == repo and k["type"] == "partial" and k["cls"] == "fake"}
    rl = {k["num"] for k in KEYS if k["repo"] == repo and k["type"] == "partial" and k["cls"] == "real"}
    shared[split] = sorted(fk & rl)[:30]
PARTIAL_TYPE = {"pairs_measured": 0, "measurements": []}
from PIL import Image
import io
for split, ids in shared.items():
    repo = opensdi.REPOS[split]
    want = {k["key"]: k for k in KEYS if k["repo"] == repo and k["type"] == "partial" and k["num"] in set(ids)}
    by_shard = collections.defaultdict(set)
    for key, k in want.items():
        by_shard[k["shard"]].add(key)
    got = {}
    for shard, ks in by_shard.items():
        for rg in opensdi.iter_row_groups(repo, shard, ["key", "image", "mask"], fs=fs):
            for r in rg:
                if r["key"] in ks:
                    got[r["key"]] = r
    for n in ids:
        f = next((g for kk, g in got.items() if "/fake/" in kk and opensdi.parse_key(kk)["num"] == n), None)
        rr = next((g for kk, g in got.items() if "/real/" in kk and opensdi.parse_key(kk)["num"] == n), None)
        if not (f and rr and f.get("mask")):
            continue
        e = np.asarray(Image.open(io.BytesIO(f["image"]["bytes"])).convert("RGB")); o = np.asarray(Image.open(io.BytesIO(rr["image"]["bytes"])).convert("RGB"))
        m = np.asarray(Image.open(io.BytesIO(f["mask"]["bytes"])).convert("L"))
        if e.shape != o.shape or m.shape != e.shape[:2]:
            PARTIAL_TYPE["measurements"].append({"id": n, "note": "shape mismatch"}); continue
        st, _ = tgif.change_stats(e, o, m)
        PARTIAL_TYPE["measurements"].append({"split": split, "id": n, **{k: st[k] for k in ("diff_mask_auc", "identical_out_mask", "changed_out_mask", "mask_area")}})
ms = [x for x in PARTIAL_TYPE["measurements"] if "identical_out_mask" in x]
PARTIAL_TYPE["pairs_measured"] = len(ms)
if ms:
    io_ = [x["identical_out_mask"] for x in ms]
    PARTIAL_TYPE.update(n_spliced_like=sum(v >= 0.9 for v in io_), n_regenerated_like=sum(v <= 0.5 for v in io_),
                        n_between=sum(0.5 < v < 0.9 for v in io_), median_identical_out=float(np.median(io_)))
PARTIAL_TYPE["conclusion"] = "mixed: keep edit_kind = unverified_partial (no pixel labels); image-level external test only"
progress.atomic_write_json(f"{WORK}/reports/opensdi_partial_edit_type.json", PARTIAL_TYPE)
print(json.dumps({k: v for k, v in PARTIAL_TYPE.items() if k != "measurements"}, indent=1))
SYNC.now("F_analysis")
""")

md(r"""
## FB. Class F builder (fully AI-generated), with photo-id isolation and source checks
* **Candidates:** OpenSDI_train `entire/sd15` ids that have both a fake and its COCO source photo.
* **Held-out ids removed:** every id in OpenSDI_test (all generators and classes), the unstructured test keys, all TGIF splits,
  CocoGlide and SuSy. Counts per reason are reported.
* **Split:** a stable hash of the photo id: 70 % training, 15 % validation, 15 % `testing_candidate`. The F test part is **not** added
  to the frozen test split without your approval.
* **Source checks:**
  * each fake must be unrelated to its source photo (NCC < 0.6);
  * `F_COCO_CHECK` reals are compared pixel-for-pixel with `images.cocodataset.org/train2017`.
* Original bytes are kept unchanged, with their SHA-256. Rejects are recorded.
""")
code(r"""
t0 = time.time()
HELD = fclass.heldout_groups(IDX, RES, RES["tgif_coco_ids"])
KEEP, F_EXCL = fclass.candidates(IDX, HELD)
SEL = fclass.select(KEEP, F_PAIRS, seed=SEED)
print("candidates after hold-out:", len(KEEP), "| excluded:", F_EXCL, "| selected:", len(SEL), dict(collections.Counter(s["split"] for s in SEL)))
if not PR.done("fclass", ("v1",)):
    frows, frej = fclass.fetch(SEL, opensdi.REPOS["train"], FCLASS_DIR, RAW, fs=fs, log=print)
    PR.complete("fclass", ("v1",), {"rows": frows, "rejects": frej}, {"selected": len(SEL), "rows": len(frows), "rejected": len(frej)})
FROWS, FREJ = PR.gather("fclass", "rows"), PR.gather("fclass", "rejects")
COCO_CHECK = fclass.verify_coco(FROWS, RAW, n=F_COCO_CHECK, seed=SEED)
F_GROUPS_BY_SPLIT = collections.defaultdict(set)
for r in FROWS:
    F_GROUPS_BY_SPLIT[r["split"]].add(r["group_id"])
F_ISOLATION = {"groups_in_multiple_splits": sum(1 for g in set().union(*F_GROUPS_BY_SPLIT.values())
                                                if sum(g in s for s in F_GROUPS_BY_SPLIT.values()) > 1) if FROWS else 0,
               "overlap_with_heldout": {k: len({r["group_id"] for r in FROWS} & v) for k, v in HELD.items()},
               "pixel_md5_duplicates": sum(1 for v in collections.Counter(r["pixel_md5"] for r in FROWS).values() if v > 1)}
FCLASS_REPORT = {"candidates_after_holdout": len(KEEP), "excluded": F_EXCL, "selected_pairs": len(SEL),
                 "rows_by_split_class": {f"{s}|{c}": n for (s, c), n in collections.Counter((r["split"], r["image_class"]) for r in FROWS).items()},
                 "rejects": dict(collections.Counter(r["stage"] for r in FREJ)), "reject_examples": FREJ[:10],
                 "ncc_fake_vs_source": {"median": float(np.median([r["ncc_fake_vs_source"] for r in FROWS if r["image_class"] == "F"])) if FROWS else None,
                                        "max": float(max([r["ncc_fake_vs_source"] for r in FROWS if r["image_class"] == "F"], default=0))},
                 "coco_source_check": COCO_CHECK, "isolation": F_ISOLATION,
                 "test_part_status": "testing_candidate: pending approval, not in the frozen test split"}
progress.atomic_write_json(f"{WORK}/reports/fclass_report.json", FCLASS_REPORT)
print(json.dumps({k: v for k, v in FCLASS_REPORT.items() if k != "reject_examples"}, indent=1, default=str)[:3000])
print("backup:", backup_dataset("fclass"))
stage_end("FB_fclass", t0)
""")

md(r"""
## H. Shortcut analysis
Policies: `raw`, `loader` (training augmentation), `canonical` (random resize + JPEG), and `matched`
(random square crop resized to 512 + JPEG, which removes size and aspect, as a tile-based model sees images).
**Class F gate:** probe AUC for F vs its *same-source* COCO photos, under `matched`: ≤ 0.65 PASS, ≤ 0.75 WARN, otherwise FAIL.
""")
code(r"""
t0 = time.time()
matched_A = registry.matched_authentic(ROWS)
TG = [r for r in ROWS + NROWS if r["image_class"] in "NP" or r["image_path"] in matched_A]
META_SC = {"tgif_only": shortcuts.analyze(TG), "tgif_plus_F": shortcuts.analyze(TG + [r for r in FROWS if r["image_class"] == "F"])}
print(shortcuts.format_table(META_SC["tgif_only"]))
rng = np.random.default_rng(SEED)
def pick(rows, n):
    return [rows[i] for i in rng.permutation(len(rows))[:n]]
F_ = [r for r in FROWS if r["image_class"] == "F" and r["split"] == "training"]
FA_ = [r for r in FROWS if r["image_class"] == "A" and r["split"] == "training"]
CONTRASTS = {"F_vs_same_source_A (GATE)": (pick(FA_, PROBE_PER_CLASS), pick(F_, PROBE_PER_CLASS)),
             "F_vs_tgif_A_N_P": (pick(TG, PROBE_PER_CLASS), pick(F_, PROBE_PER_CLASS)),
             "coco_train_A_vs_tgif_A (source)": (pick([r for r in TG if r["image_class"] == "A"], PROBE_PER_CLASS), pick(FA_, PROBE_PER_CLASS)),
             "N_vs_P (tgif)": (pick([r for r in TG if r["image_class"] == "N"], PROBE_PER_CLASS), pick([r for r in TG if r["image_class"] == "P"], PROBE_PER_CLASS))}
PROBE = {}
for name, (neg, pos) in CONTRASTS.items():
    if not neg or not pos:
        PROBE[name] = "class missing"; print(name, "class missing"); continue
    rows = neg + pos; y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; g = [r["group_id"] for r in rows]
    PROBE[name] = {pol: probe.probe_auc(probe.feature_table(rows, RAW, pol, seed=SEED), y, g) for pol in ("raw", "loader", "canonical", "matched")}
    print(f"{name:36s}", {pol: PROBE[name][pol]["probe_auc"] for pol in PROBE[name]})
gate_auc = PROBE.get("F_vs_same_source_A (GATE)", {}).get("matched", {}).get("probe_auc") if isinstance(PROBE.get("F_vs_same_source_A (GATE)"), dict) else None
F_GATE = {"policy": "matched", "auc": gate_auc, "status": fclass.gate(gate_auc) if gate_auc is not None else "FAIL (no F)"}
print("CLASS F SHORTCUT GATE:", F_GATE)
progress.atomic_write_json(f"{WORK}/reports/shortcuts.json", {"metadata": META_SC, "pixel_probe": PROBE, "f_gate": F_GATE})
stage_end("H_shortcuts", t0)
""")

md(r"""
## I. LaMa: reference check and diagnosis (always saved), edits only if the check passes
`reports/lama_reference_diagnosis.json` is written on every run. Below 30 dB no LaMa edits are made; the
notebook continues, and LaMa stays excluded from accepted evaluation.
""")
code(r"""
t0 = time.time()
LAMA_STATUS = {"run": RUN_LAMA}
if RUN_LAMA:
    model = lama.LamaONNX()
    REF = model.verify_reference(); print("reference check:", REF)
    DIAG = model.diagnose_reference()
    DIAG["reference_check"] = REF
    progress.atomic_write_json(f"{WORK}/reports/lama_reference_diagnosis.json", DIAG)
    print("diagnosis best variant:", DIAG["best"])
    LAMA_STATUS.update(reference_psnr_db=REF["psnr_vs_reference_db"], passed=REF["psnr_vs_reference_db"] >= 30)
    if LAMA_STATUS["passed"] and not PR.done("lama", ("testing",)):
        src = {}
        for r in ROWS:
            if r["split"] == "testing" and r["image_class"] == "P":
                src.setdefault((r["orig_path"], r["mask_path"]), r)
        src = [src[k] for k in sorted(src)][:LAMA_N]
        LR, LF = [], []
        for r in src:
            o = np.asarray(Image.open(os.path.join(RAW, r["orig_path"])).convert("RGB"))
            m = np.asarray(Image.open(os.path.join(RAW, r["mask_path"])).convert("L"))
            try:
                e, info = model.edit(o, m)
            except ValueError as ex:
                LF.append({"matched_to": r["sample_id"], "reason": str(ex)}); continue
            out = os.path.join(DERIVED, "lama", "testing", r["category"], os.path.basename(r["mask_path"])[:-4] + "__lama.png")
            os.makedirs(os.path.dirname(out), exist_ok=True); Image.fromarray(e).save(out)
            LR.append({**lama.lama_row(r, e, info, out, RAW), "lama_reference_ok": True, "lama_reference_psnr_db": REF["psnr_vs_reference_db"]})
        PR.complete("lama", ("testing",), {"rows": LR, "rejects": LF}, {"reference": REF, "made": len(LR), "failed": len(LF)})
    elif not LAMA_STATUS["passed"]:
        print(f"LaMa reference check FAILED ({REF['psnr_vs_reference_db']} dB < 30): no LaMa edits; LaMa excluded from evaluation.")
LROWS = PR.gather("lama", "rows") if LAMA_STATUS.get("passed") else []
ok, problems = lama.audit(LROWS) if LROWS else (None, [])
LAMA_AUDIT = {**LAMA_STATUS, "rows": len(LROWS), "labels_ok": ok, "problems": problems[:20],
              "accepted_for_evaluation": bool(LAMA_STATUS.get("passed") and ok)}
progress.atomic_write_json(f"{WORK}/reports/lama_audit.json", LAMA_AUDIT)
if LROWS:
    print("backup:", backup_dataset("tgif_derived_lama"))
print(json.dumps(LAMA_AUDIT, indent=1))
stage_end("I_lama", t0)
""")

md("## J. Leakage checks (TGIF splits, F isolation, external sets, duplicates)")
code(r"""
ALL = ROWS + NROWS + FBROWS + LROWS + FROWS
os_ids = collections.defaultdict(set)
for k in KEYS:
    os_ids[f"opensdi_{k['repo'].split('_')[-1]}_{k['type']}"].add(opensdi.group_of(k["type"], k["num"]))
LEAK = {"groups_in_multiple_tgif_splits": registry.split_consistency([r for r in ALL if r["dataset"] == "tgif"]),
        "external_overlap_with_tgif_pilot": registry.cross_dataset_overlap([r for r in ALL if r["dataset"] == "tgif"],
                                                                           {**{k: v for k, v in ext.items() if not k.startswith("tgif_")}, **os_ids}),
        "fclass_isolation": F_ISOLATION,
        "fclass_groups_vs_tgif_pilot": len({r["group_id"] for r in FROWS} & {r["group_id"] for r in ALL if r["dataset"] == "tgif"}),
        "lama_rows_outside_testing": sum(1 for r in LROWS if r["split"] != "testing"),
        "nonai_donor_from_same_group": sum(1 for r in NROWS + FBROWS if r.get("donor_group") == r["group_id"])}
md5 = collections.defaultdict(list)
for r in ALL:
    if r.get("pixel_md5"):
        md5[r["pixel_md5"]].append(r)
LEAK["exact_duplicate_sets"] = {"total": sum(1 for v in md5.values() if len(v) > 1),
                                "cross_split": sum(1 for v in md5.values() if len(v) > 1 and len({x["split"] for x in v}) > 1),
                                "cross_class": sum(1 for v in md5.values() if len(v) > 1 and len({x["image_class"] for x in v}) > 1)}
progress.atomic_write_json(f"{WORK}/reports/leakage.json", LEAK)
print(json.dumps(LEAK, indent=1, default=str)[:3000])
SYNC.now("J_leakage")
""")

md(r"""
## K. Decisions, frozen-test guard, comparison with run 1, report and manifest
* **D1:** shift-corrected rows get `pixel_eval = False`; their labels are unchanged.
* **D3:** rejects stay in `rejects_all.jsonl` only.
* **Frozen test:** testing rows that are not in the frozen list are flagged `not_in_frozen_test` and excluded from evaluation.
""")
code(r"""
DEC_COUNTS = policy.apply_decisions(ALL)
GUARD = policy.frozen_test_guard(ALL)
CMP = policy.compare_to_run1(ROWS + NROWS, REJ, NFAIL)
print("decisions applied:", DEC_COUNTS)
print("frozen test guard:", {k: v for k, v in GUARD.items() if not k.endswith("examples")})
print("reproducibility vs run 1:", {k: v for k, v in CMP.items() if k not in ("examples", "note")})
def dsize(p):
    return round(sum(os.path.getsize(os.path.join(a, f)) for a, _, fs_ in os.walk(p) for f in fs_) / 1e9, 3) if os.path.isdir(p) else 0
P_ = [r for r in ROWS if r["image_class"] == "P"]
REPORT = {
    "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": RUN_ID, "store": SINK.kind, "pilot": PILOT,
    "tgif": {"edited_seen": len(P_) + len([r for r in REJ if r["image_class"] == "P"]), "valid_pairs": len(P_),
             "valid_by_path": dict(collections.Counter(r.get("validation_path") for r in P_)), "rejects": len(REJ),
             "rejects_by_stage_criterion": {"|".join(map(str, k)): v for k, v in collections.Counter(
                 (r["split"], r.get("reject_stage"), r["variant"], criterion(r)) for r in REJ).items()},
             "wrong_category_control_median_auc": float(np.median([r["wrong_category_mask_auc"] for r in P_ if r.get("wrong_category_mask_auc") is not None] or [np.nan]))},
    "class_distribution": {f"{s}|{c}": n for (s, c), n in collections.Counter((r["split"], r["image_class"]) for r in ALL).items()},
    "generator_distribution": {f"{s}|{g}": n for (s, g), n in collections.Counter((r["split"], r["generator"]) for r in ALL if r["image_class"] in "PF").items()},
    "groups_per_split": {s: len({r["group_id"] for r in ALL if r["split"] == s}) for s in {r["split"] for r in ALL}},
    "nonai": {"made": len(NROWS), "failed": len(NFAIL), "fallback_set_made": len(FBROWS), "fallback_failed": len(FBFAIL)},
    "fclass": FCLASS_REPORT, "f_shortcut_gate": F_GATE, "lama": LAMA_AUDIT,
    "opensdi_partial_edit_type": {k: v for k, v in PARTIAL_TYPE.items() if k != "measurements"},
    "decisions": DECISIONS, "decision_counts": DEC_COUNTS, "frozen_test_guard": GUARD, "reproducibility_vs_run1": CMP,
    "leakage": LEAK, "stage_seconds": TIMES,
    "storage_GB": {"raw_tgif": dsize(TGIF_ROOT), "derived": dsize(DERIVED), "fclass": dsize(FCLASS_DIR), "work": dsize(WORK)},
}
progress.atomic_write_json(f"{WORK}/reports/phase2_colab_pilot_report.json", REPORT)
progress.atomic_write_jsonl(f"{WORK}/manifests/phase2_colab_pilot_manifest.jsonl", ALL)
progress.atomic_write_jsonl(f"{WORK}/manifests/nonai_failures.jsonl", NFAIL)
progress.atomic_write_jsonl(f"{WORK}/manifests/nonai_fallback_set.jsonl", FBROWS)
progress.atomic_write_jsonl(f"{WORK}/manifests/fclass_rejects.jsonl", FREJ)
print(json.dumps({k: REPORT[k] for k in ("tgif", "class_distribution", "nonai", "f_shortcut_gate", "storage_GB", "stage_seconds")}, indent=1, default=str)[:4000])
SYNC.now("K_report")
""")

md(r"""
## L. Dataset archives, verified upload, storage summary
Every archive is uploaded to the store and its checksum is compared with the local file. Phase 3 checkpoints:
`backup.backup_checkpoint(path, local_dir)` followed by `remote.put_verified(SINK, file, f"{RUN_ID}/checkpoints/<name>")`.
""")
code(r"""
t0 = time.time()
BK = {name: backup_dataset(name) for name in ARCHIVES}
raw_sums = {}
for a, _, fs_ in os.walk(TGIF_ROOT):
    for f in fs_:
        p = os.path.join(a, f); raw_sums[os.path.relpath(p, RAW).replace(os.sep, "/")] = backup.sha256_file(p)
progress.atomic_write_json(f"{WORK}/reports/tgif_raw_pilot_sha256.json", raw_sums)
progress.atomic_write_json(f"{WORK}/reports/backup_index.json", {"store": SINK.kind, "run_id": RUN_ID, "archives": BK})
stage_time("L_backup", t0)
SYNC.now("L_final")
print("\nSTORAGE SUMMARY (store:", SINK.kind, ")")
for f in SINK.list(f"{RUN_ID}/"):
    print("  ", f)
if PERSISTENT:
    print(f"\nRun '{RUN_ID}' is stored in: {SINK.kind}. After a runtime reset, Run all with the same RUN_ID restores it.")
else:
    z = SINK.download_zip(f"aawf_{RUN_ID}")
    print(f"\nNOT persistent: download {z} now. To resume later, upload it as /content/aawf_export.zip.")
""")


def main():
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}, "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 0}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = pathlib.Path(__file__).resolve().parents[1] / "colab" / "Phase2_Data_Infrastructure.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, f"({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
