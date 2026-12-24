"""Run 3 FLUX crash diagnosis - READ-ONLY (writes nothing, changes no status, generates nothing).

Colab: paste into one cell and run. Best in the SAME runtime that crashed (if it is still connected, its /content
files show how far FLUX got); a new runtime still checks Drive. CPU runtime is fine. HF_TOKEN secret: optional
(used only to read FLUX file headers, a few KB).
Laptop test: python run3_flux_crash_diagnose.py <store_root> <package_zip> [<vm_base>]
"""
import glob, hashlib, json, os, sys, tarfile, zipfile

if len(sys.argv) >= 3:
    STORE, PKG = sys.argv[1], sys.argv[2]
    BASE = sys.argv[3] if len(sys.argv) > 3 else "/nonexistent"
    TOKEN = None
else:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    STORE, PKG, BASE = "/content/drive/MyDrive/AAWF/phase2_store", "/content/drive/MyDrive/AAWF/aawf_colab_package.zip", "/content"
    try:
        TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        TOKEN = None
RUN, FLUX = f"{STORE}/run3_validation", "flux1_schnell"
DONE_GENS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"]
SNAP = f"{RUN}/evidence/pre_flux_retry"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def state(path):
    out = {}
    with tarfile.open(path) as t:
        for m in t:
            if m.isfile() and m.name.endswith((".json", ".jsonl")) and "/reviews/" not in m.name:
                out[m.name] = t.extractfile(m).read()
    return out


def gb(n):
    return round(n / 1e9, 2)


ok = {}
z = zipfile.ZipFile(PKG)
rec1 = json.loads(z.read("ai_detection_module/data/resources/run3_attempt1_record.json"))
models = z.read("ai_detection_module/data/fgen.py").decode()

print("=" * 30, "1. Stored stage records (Drive)")
S = state(f"{RUN}/work_state_gpu.tar")
SS = json.loads(S["reports/stage_status.json"])
for name, r in SS.items():
    print(f"  {name:22s} {r.get('status'):26s} started {r.get('started')}  finished {r.get('finished')}  "
          f"attempts {[(a.get('status'), a.get('started')) for a in r.get('attempts', [])]}")
fx = SS.get(f"G2_{FLUX}", {})
print("  FLUX error text:", fx.get("error"))
for n in ("reports/run_complete.json", "reports/run_incomplete.json"):
    if n in S:
        r = json.loads(S[n]); print(f"  {n}: checked {r.get('checked')} problems {r.get('problems')}")
M = json.loads(S.get("reports/f2_model_measurements.json", b"{}"))
print("  FLUX measurements stored (from the last FLUX attempt that ENDED; a killed attempt writes none):", M.get(FLUX))
for p in ("work_state_gpu.tar", "work_state_gpu.prev.tar"):
    if os.path.exists(f"{RUN}/{p}"):
        import time
        print(f"  {p}: {gb(os.path.getsize(f'{RUN}/{p}'))} GB, modified {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(f'{RUN}/{p}')))}")

print("=" * 30, "2. Completed generators unchanged? (Drive)")
D = {}
for line in S.get("progress.jsonl", b"").decode().splitlines():
    if line.strip():
        r = json.loads(line)
        (D.pop(tuple(r["unit"]), None) if r.get("forget") else D.__setitem__(tuple(r["unit"]), r))
units = {g: sorted(int(u[2]) for u in D if u[0] == "f2gen" and u[1] == g) for g in DONE_GENS + [FLUX]}
print("  done units:", units, "| VAE control:", {g: ("f2vae", g) in D for g in DONE_GENS + [FLUX]})
regen = json.loads(S["reports/regenerations.json"]) if "reports/regenerations.json" in S else {}
print("  PixArt reset record:", list(regen.get("resets", {})))
ok["three_generators_6_of_6"] = all(units[g] == list(range(6)) and ("f2vae", g) in D for g in DONE_GENS)
ok["pixart_reset_once"] = list(regen.get("resets", {})) == ["pixart_sigma_512"]
ev = f"{RUN}/evidence/attempt1"
ok["attempt1_evidence_16_verified"] = all(os.path.exists(f"{ev}/{r}") and sha(f"{ev}/{r}") == w for r, w in rec1["files"].items())

print("=" * 30, "3. Pre-FLUX snapshot (Drive)")
if os.path.exists(f"{SNAP}/inventory.json"):
    inv = json.load(open(f"{SNAP}/inventory.json"))
    files = inv.get("files", {})
    snap_ok = {p: os.path.exists(f"{SNAP}/{p}") and sha(f"{SNAP}/{p}") == h for p, h in files.items()}
    live_same = {p: os.path.exists(f"{RUN}/{p}") and sha(f"{RUN}/{p}") == h for p, h in files.items() if p.startswith("datasets/")}
    parts_now = {n: hashlib.sha256(b).hexdigest() for n, b in S.items() if n.startswith("parts/") and FLUX not in n}
    pchg = [n for n, h in inv.get("part_sha256", {}).items() if parts_now.get(n) != h]
    print(f"  snapshot taken {inv.get('time')}: {sum(snap_ok.values())}/{len(files)} files verified in the snapshot")
    print(f"  live non-FLUX archives identical to the snapshot: {sum(live_same.values())}/{len(live_same)}", [p for p, v in live_same.items() if not v])
    print(f"  non-FLUX batch records changed since the snapshot: {pchg[:5]}")
    ok["snapshot_exists_16_files_verified"] = len(files) == 16 and all(snap_ok.values())
    ok["non_flux_archives_unchanged_since_snapshot"] = all(live_same.values()) and len(live_same) == 14
    ok["non_flux_batch_records_unchanged_since_snapshot"] = not pchg
else:
    print("  NO SNAPSHOT at", SNAP)
    ok["snapshot_exists_16_files_verified"] = False

print("=" * 30, "4. How far FLUX got (this VM; only if the crashed runtime is still connected)")
cache = glob.glob(f"{BASE}/hf_cache/models--black-forest-labs--FLUX.1-schnell")
emb = glob.glob(f"{BASE}/aawf_data/f2_embeddings/{FLUX}_*.pt")
outs = glob.glob(f"{BASE}/aawf_data/f2/{FLUX}/*/*.png")
if not os.path.isdir(f"{BASE}/aawf_data"):
    phase = "UNKNOWN from the VM: this is a new runtime (VM files are gone). Use the crash message, cell output and runtime log."
else:
    inc = glob.glob(f"{cache[0]}/blobs/*.incomplete") if cache else []
    blobs = sum(os.path.getsize(p) for p in glob.glob(f"{cache[0]}/blobs/*")) if cache else 0
    snap = glob.glob(f"{cache[0]}/snapshots/*/*") if cache else []
    print(f"  FLUX cache: {'present' if cache else 'absent'}, {gb(blobs)} GB, incomplete downloads {len(inc)}, top-level entries {sorted(os.path.basename(s) for s in snap)}")
    print(f"  FLUX prompt embeddings saved: {len(emb)} / 60 | FLUX images written: {len(outs)}")
    if not cache:
        phase = ("UNKNOWN from the VM: no FLUX download folder. Either this is not the runtime that crashed, or the kill "
                 "happened before the download started. Use the crash message, cell output and runtime log.")
    elif inc or "transformer" not in {os.path.basename(s) for s in snap}:
        phase = "DOWNLOAD (model files incomplete)"
    elif not emb:
        phase = "PROMPT ENCODING (download finished, no embedding saved: the kill happened while loading/running the text encoders)"
    elif not outs:
        phase = "TRANSFORMER LOADING (60 embeddings saved, no image yet)"
    else:
        phase = "INFERENCE (some images written, no batch of 10 completed)"
    try:
        import psutil
        vm = psutil.virtual_memory(); print(f"  RAM now: total {gb(vm.total)} GB, available {gb(vm.available)} GB")
    except Exception:
        pass
print("  ->", phase)

print("=" * 30, "5. FLUX text-encoder storage dtype (file headers only)")
try:
    from huggingface_hub import HfApi
    api, repo = HfApi(), "black-forest-labs/FLUX.1-schnell"
    rev = models.split('"black-forest-labs/FLUX.1-schnell", "revision": "')[1].split('"')[0]
    names = [f.path for f in api.list_repo_tree(repo, revision=rev, token=TOKEN, recursive=True)
             if f.path.endswith(".safetensors") and f.path.split("/")[0] in ("text_encoder", "text_encoder_2", "transformer")]
    for sub in ("text_encoder", "text_encoder_2", "transformer"):
        pc = {}
        for fn in [n for n in names if n.startswith(sub + "/")]:
            for t in api.parse_safetensors_file_metadata(repo, fn, revision=rev, token=TOKEN).tensors.values():
                n_ = 1
                for d_ in t.shape:
                    n_ *= d_
                pc[t.dtype] = pc.get(t.dtype, 0) + n_
        print(f"  {sub}: parameters by stored dtype {pc} (~{gb(sum(v * (4 if k == 'F32' else 2) for k, v in pc.items()))} GB on disk)")
except Exception as e:
    print("  could not read headers:", type(e).__name__, str(e)[:200])

print("\nCHECKS (preservation):")
for k, v in ok.items():
    print(f"  {'OK  ' if v else 'FAIL'} {k}")
print("\nNothing was written. Send me this whole output, plus the Colab crash message and the last lines printed by cell G2.")
