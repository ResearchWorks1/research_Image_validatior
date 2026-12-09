# Phase 2 run 2: export from Google Drive, import, validate

Nothing here changes datasets, labels, splits, the frozen test split or run 1. The import writes only to
`data\colab_runs\phase2_run2_clean\`, never overwrites a file, and the validator only reads.

## 1. Download from Google Drive (you, in the browser, about 5–15 min)
1. Open https://drive.google.com > **My Drive > AAWF > phase2_store > run2_clean**.
2. You should see:
   * `work_state.tar` (about 95 MB): reports, manifests, review sheets, progress. **Required.**
   * `work_state.prev.tar`: the previous saved state. Optional.
   * `datasets/`, containing 5 × `<name>.tar` + 5 × `<name>.manifest.json`: fclass, reviews, tgif_derived_change,
     tgif_derived_fallback, tgif_derived_nonai.
     * The manifests are **required** for the missing-files check (7.2).
     * The `.tar` files are needed for the archive integrity check (7.1); without them 7.1 is graded BLOCKED.
3. Easiest: right-click the **run2_clean** folder > **Download**. Drive zips it. Large folders arrive as several zips
   (`run2_clean-2026…-001.zip`, `-002.zip`, …); keep all of them and do not unpack them.
   * If the zip is too large for you, download `work_state.tar` and the whole `datasets` folder separately; any mix of zips and files works.
4. Move the downloads into a new, empty folder: `.\data\incoming\run2_clean\`.

## 2. Import (laptop, about 1–5 min; light on memory: files are streamed)
```powershell
cd .
.venv\Scripts\python.exe tools\import_phase2_run.py data\incoming\run2_clean --run-id run2_clean
```
Expected:
* `store files: N (N new, 0 already present)`
* `work_state.tar: ~50+ files unpacked`
* one line per archive, `verified (… files)`, or `tar_not_downloaded` if you skipped the `.tar` files.

Re-running is safe: it only adds missing files. `import_record.json` stores the sha256 of every imported file.

## 3. Validate (laptop, under 1 min)
```powershell
.venv\Scripts\python.exe tools\validate_phase2_run2.py
```
This writes `reports\PHASE2_RUN2_VALIDATION.md` and `reports\phase2_run2_validation.json`. Each criterion is graded PASS / FAIL / BLOCKED.
I then review the evidence and write the run-2 conclusions. No threshold, label or split is changed without your approval.

## Criteria (what the validator checks)
| Area | Checks |
|---|---|
| 1 TGIF | exact reproduction of run 1's accepted/rejected ids and P/A pixel MD5s; reject records + review sheets; D3 quarantine; photo-level split leakage, duplicates, donors; frozen test guard (905 rows, file unchanged); wrong-category control |
| 2 Non-AI | counts and the 29 failure records identical to run 1 (D2); fallback set separate, traceable, out of test evaluation; same original + mask as matched P; quality not below run-1 minimum; A/N/P metadata shortcut flags |
| 3 OpenSDI / F | 300,824 rows scanned; packaged index matches; partial = unverified; F isolation recomputed against all held-out id sets; F paired with its source photo in the same split; NCC < 0.60; COCO pixel check |
| 4 F shortcuts | gate: matched probe F vs same-source A ≤ 0.65 (readiness report §5); source-domain probes (no approved threshold → BLOCKED if > 0.65); raw metadata flags |
| 5 LaMa | reference ≥ 30 dB; exclusion enforced; diagnosis present |
| 6 Labels | class derived from edit kind; TGIF -sp/-fr; F only OpenSDI entire/fake; unchanged vs run 1; D1 = 52 rows pixel_eval False; A/N/P/F present in training and validation; F in frozen test = BLOCKED (approval) |
| 7 Backup | archive tar + member sha256; every manifest path present in an archive or the raw TGIF sha256 list; work_state complete |
| 8 Readiness | R1–R3 from the readiness report §8; overall verdict |
