"""READ-ONLY check of the run-3 PixArt diagnostic records on Drive (no GPU, writes nothing).

Colab: new notebook, CPU runtime is enough. Paste this whole file into one cell and run it.
Laptop test: python run3_check_diagnostic_records.py <store_root> <package_zip>
"""
import hashlib, json, os, sys, zipfile

if len(sys.argv) == 3:
    STORE, PKG = sys.argv[1], sys.argv[2]
else:
    from google.colab import drive
    drive.mount("/content/drive")
    STORE, PKG = "/content/drive/MyDrive/AAWF/phase2_store", "/content/drive/MyDrive/AAWF/aawf_colab_package.zip"

RUN = f"{STORE}/run3_validation"
D = f"{RUN}/diagnostics/pixart_t5_fix"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ok = {}

z = zipfile.ZipFile(PKG)
info = json.loads(z.read("ai_detection_module/PACKAGE_INFO.json"))
rec = json.loads(z.read("ai_detection_module/data/resources/run3_attempt1_record.json"))
print("package:", info.get("package_version"), "| sha256", sha(PKG))
ok["package_is_v8_recovery"] = info.get("package_version") == "phase2_v8_run3_recovery"

print("\nfiles in", D, ":", sorted(os.listdir(D)) if os.path.isdir(D) else "MISSING")
rp, vp = f"{D}/report.json", f"{D}/visual_confirmation.json"
R = json.load(open(rp)) if os.path.exists(rp) else {}
V = json.load(open(vp)) if os.path.exists(vp) else {}

print("\nreport.json: verdict", R.get("verdict"), "| finished", R.get("finished"))
print("  criteria:", R.get("criteria"))
for k, e in (R.get("encode") or {}).items():
    print(f"  encode {k}: non-finite {e['validity']['non_finite']}/{e['validity']['n']}")
print("  cause check:", R.get("cause_check"))
for im in R.get("images", []):
    q = im.get("clip_qc") or {}
    print(f"  {im['coco_id']}: production {im['production']} | latents {im.get('latents')} | vae {im.get('vae')} | "
          f"CLIP QC p {q.get('clip_qc_p')} passed {q.get('clip_qc_passed')}")
ok["report_verdict_PASS"] = R.get("verdict") == "PASS"
ok["report_all_criteria_true"] = bool(R.get("criteria")) and all(R["criteria"].values())

print("\nvisual_confirmation.json:", V or "MISSING")
ok["visual_confirmed_true"] = V.get("confirmed") is True
ok["confirmation_matches_this_report"] = os.path.exists(rp) and V.get("report_sha256") == sha(rp)

ev = f"{RUN}/evidence/attempt1"
bad = [rel for rel, want in rec["files"].items() if not (os.path.exists(f"{ev}/{rel}") and sha(f"{ev}/{rel}") == want)]
print(f"\nattempt-1 evidence: {len(rec['files']) - len(bad)}/{len(rec['files'])} files verified", "| problems:", bad[:5])
ok["attempt1_evidence_16_verified"] = not bad
live = [rel for rel, want in rec["files"].items() if os.path.exists(f"{RUN}/{rel}") and sha(f"{RUN}/{rel}") == want]
print(f"attempt-1 files still unchanged in the live store: {len(live)}/{len(rec['files'])} (expected all, before regeneration)")
ok["live_store_still_attempt1"] = len(live) == len(rec["files"])

print("\nCHECKS:")
for k, v in ok.items():
    print(f"  {'OK  ' if v else 'FAIL'} {k}")
print("\nREADY FOR REGENERATION (records)" if all(ok.values()) else "\nNOT READY - send me this output")
