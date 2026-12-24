"""Run 3: why are the FLUX archives missing? READ-ONLY (writes nothing, generates nothing, changes no status).

Run it in a NEW CELL of the SAME Colab runtime that ran the v9 FLUX recovery (keep that runtime connected): it then
also inspects the VM files (/content/aawf_data, /content/aawf_outbox). In a new runtime it still checks Drive.
Laptop test: python run3_flux_archive_diagnose.py <store_root> <package_zip> [<vm_base>]
"""
import collections, glob, hashlib, json, os, sys, tarfile, zipfile

if len(sys.argv) >= 3:
    STORE, PKG = sys.argv[1], sys.argv[2]
    BASE = sys.argv[3] if len(sys.argv) > 3 else "/nonexistent"
else:
    if not os.path.ismount("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    STORE, BASE = "/content/drive/MyDrive/AAWF/phase2_store", "/content"
    PKG = sorted(glob.glob("/content/drive/MyDrive/AAWF/aawf_colab_package*.zip"), key=os.path.getmtime)[-1]
RUN, FLUX = f"{STORE}/run3_validation", "flux1_schnell"
DONE_GENS = ["sdxl_base_1_0", "pixart_sigma_512", "sd35_medium"]
SNAP = f"{RUN}/evidence/pre_flux_retry"
NAMES = [f"f2_pilot_{FLUX}", f"f2_vae_{FLUX}"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def jl(b):
    return [json.loads(x) for x in b.decode().splitlines() if x.strip()]


S = {}
with tarfile.open(f"{RUN}/work_state_gpu.tar") as t:
    for m in t:
        if m.isfile() and m.name.endswith((".json", ".jsonl")) and "/reviews/" not in m.name:
            S[m.name] = t.extractfile(m).read()
J = lambda n, d=None: json.loads(S[n]) if n in S else d
SS = J("reports/stage_status.json", {})

print("=" * 25, "1. Stages (stored state)")
for n, r in SS.items():
    print(f"  {n:22s} {r.get('status'):26s} {r.get('started')} -> {r.get('finished')}  {r.get('seconds')} s")
for c in (J("reports/crash_retries.json", []) or [])[-2:]:
    print("  crash-retry log:", c.get("stage"), c.get("allowed"), c.get("reason"), str(c.get("package_sha256"))[:16])
print("  completion record:", (J("reports/run_incomplete.json") or J("reports/run_complete.json") or {}).get("problems"))

print("=" * 25, "2. FLUX batches, candidates, rejects (stored batch records)")
D = {}
for r in jl(S.get("progress.jsonl", b"")):
    (D.pop(tuple(r["unit"]), None) if r.get("forget") else D.__setitem__(tuple(r["unit"]), r))
fu = sorted((u for u in D if u[0] == "f2gen" and u[1] == FLUX), key=lambda u: int(u[2]))
for u in fu:
    i = D[u].get("info", {})
    print(f"  unit {u[2]}: made {i.get('made')}, rejected {i.get('rejected')}, {(i.get('measure') or {}).get('seconds')} s")
rows = [r for n, b in S.items() if n.startswith(f"parts/f2gen/rows/{FLUX}__") for r in jl(b)]
rej = [r for n, b in S.items() if n.startswith(f"parts/f2gen/rejects/{FLUX}__") for r in jl(b)]
F = [r for r in rows if r.get("image_class") == "F"]
print(f"  completed units {len(fu)}/6 | accepted FLUX images (F rows) {len(F)} | paired source rows {len(rows) - len(F)} | rejects {len(rej)}")
why = collections.Counter((r.get("stage"), (r.get("reason") or "")[:110]) for r in rej)
for (stg, rs), n in why.most_common(8):
    print(f"    {n:3d} x [{stg}] {rs}")
for r in rej[:3]:
    print("    e.g.", {k: r.get(k) for k in ("coco_id", "split", "seed", "stage", "reason", "invalid_output")})
vae_u = D.get(("f2vae", FLUX))
vae_rows = [r for n, b in S.items() if n.startswith(f"parts/f2vae/rows/{FLUX}") for r in jl(b)]
print(f"  VAE control unit done: {vae_u is not None} | rows {len(vae_rows)}")
print("  F rows by split:", dict(collections.Counter(r.get("split") for r in F)))

print("=" * 25, "3. FLUX measurements (memory, precision, invalid outputs)")
M = (J("reports/f2_model_measurements.json", {}) or {}).get(FLUX, {})
enc, ld = M.get("encode") or {}, M.get("load_denoiser") or {}
print("  download:", {k: (M.get("download_main") or {}).get(k) for k in ("bytes_downloaded", "seconds")})
print("  encode:", {k: enc.get(k) for k in ("seconds", "rss_peak_GB", "ram_available_min_GB", "vram_alloc_peak_GB", "t5_route", "emb_version")})
print("  embedding validity:", enc.get("embedding_validity"))
print("  text encoders:", {k: (v or {}).get("param_dtypes") for k, v in (enc.get("text_encoder_precision") or {}).items()})
print("  load_denoiser:", {k: ld.get(k) for k in ("seconds", "rss_peak_GB", "ram_available_min_GB", "vram_alloc_peak_GB", "nf4_linear_layers")})
print("  precision:", M.get("precision"))
print("  sec_per_image:", M.get("sec_per_image"), "| invalid_outputs:", M.get("invalid_outputs"), "| failure:", M.get("failure"))

print("=" * 25, "4. Checks, report, archive index (stored)")
K = J("reports/f2_pilot_generation_report.json", {}) or {}
print("  K made (FLUX):", {k: v for k, v in (K.get("made_by_generator_split") or {}).items() if FLUX in k})
print("  K rejects (FLUX):", {k: v for k, v in (K.get("rejects_by_generator_stage") or {}).items() if FLUX in k})
q = K.get("clip_qc") or {}
print("  CLIP QC (R3-D23, mode %s): n %s, fail %s" % (q.get("mode"), (q.get("n_by_generator") or {}).get(FLUX), (q.get("fail_by_generator") or {}).get(FLUX)))
C = J("reports/f2_checks.json", {}) or {}
print("  G3 FLUX pairs checked:", ((C.get("by_generator") or {}).get(FLUX) or {}).get("ncc64", {}) or "none")
BI = J("reports/backup_index_gpu.json", {}) or {}
for n in NAMES:
    print(f"  L backup index {n}:", {k: v for k, v in (BI.get(n) or {"not in index": "source folder did not exist at stage L"}).items() if k != "files"})

print("=" * 25, "5. Drive: FLUX archives and protected files")
print("  FLUX files in datasets/:", sorted(os.path.basename(p) for p in glob.glob(f"{RUN}/datasets/*{FLUX}*")) or "none")
rec1 = json.loads(zipfile.ZipFile(PKG).read("ai_detection_module/data/resources/run3_attempt1_record.json"))
ok = {"attempt1_evidence_16_verified": all(os.path.exists(f"{RUN}/evidence/attempt1/{r}") and sha(f"{RUN}/evidence/attempt1/{r}") == w
                                           for r, w in rec1["files"].items())}
inv = json.load(open(f"{SNAP}/inventory.json")) if os.path.exists(f"{SNAP}/inventory.json") else None
if inv:
    ok["pre_flux_snapshot_16_verified"] = len(inv["files"]) == 16 and all(os.path.exists(f"{SNAP}/{p}") and sha(f"{SNAP}/{p}") == h for p, h in inv["files"].items())
    ok["non_flux_archives_identical_to_snapshot"] = all(os.path.exists(f"{RUN}/{p}") and sha(f"{RUN}/{p}") == h
                                                        for p, h in inv["files"].items() if p.startswith("datasets/"))
    parts = {n: hashlib.sha256(b).hexdigest() for n, b in S.items() if n.startswith("parts/") and FLUX not in n}
    ok["non_flux_batch_records_identical_to_snapshot"] = all(parts.get(n) == h for n, h in inv["part_sha256"].items())
else:
    ok["pre_flux_snapshot_exists"] = False

print("=" * 25, "6. This VM (only if it is the runtime that ran the FLUX recovery)")
vm = os.path.isdir(f"{BASE}/aawf_data")
cnt = lambda d: collections.Counter(os.path.splitext(f)[1] for _, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else None
vm_f = cnt(f"{BASE}/aawf_data/f2/{FLUX}")
vm_v = cnt(f"{BASE}/aawf_data/f2_vae_control/{FLUX}")
print("  VM work folder present:", vm)
print(f"  {BASE}/aawf_data/f2/{FLUX}:", dict(vm_f) if vm_f is not None else "does not exist")
print(f"  {BASE}/aawf_data/f2_vae_control/{FLUX}:", dict(vm_v) if vm_v is not None else "does not exist")
print("  outbox FLUX archives:", sorted(os.path.basename(p) for p in glob.glob(f"{BASE}/aawf_outbox/*{FLUX}*")) or "none")
print("  FLUX prompt embeddings on VM:", len(glob.glob(f"{BASE}/aawf_data/f2_embeddings/{FLUX}_*.pt")))
other = [p for p in glob.glob(f"{BASE}/**/*{FLUX}*", recursive=True) if "/drive/" not in p and "hf_cache" not in p][:10]
print("  other FLUX paths on VM:", other or "none")

print("=" * 25, "VERDICT")
n_img = sum(v for k, v in (vm_f or {}).items() if k in (".png", ".jpg"))
if not F:
    print("  NO FLUX IMAGE WAS ACCEPTED: all", len(rej), "FLUX outputs were rejected (reasons above). The archives are missing")
    print("  because there was nothing to archive (backup 'skipped: empty'). Archive-only recovery is NOT possible;")
    print("  nothing was lost. The rejection cause must be investigated before any new FLUX generation.")
elif vm and n_img:
    print(f"  {len(F)} accepted FLUX images recorded and {n_img} image files on this VM: an archive-only recovery may be possible.")
else:
    print(f"  {len(F)} accepted FLUX images are recorded but their files are NOT on this VM: they cannot be archived without regeneration.")
print("\nPRESERVATION:")
for k, v in ok.items():
    print(f"  {'OK  ' if v else 'FAIL'} {k}")
print("\nNothing was written. Send me this whole output.")
