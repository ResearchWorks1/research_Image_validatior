# Phase 2 run 3 recovery: PixArt diagnostic, step by step (free Colab T4)

**Approved 2026-11-22.**
* This step runs **only the 3-image diagnostic**.
* It generates no dataset images and changes no dataset.
* Regenerating all 60 PixArt images is a later, separate step. It needs your approval of the diagnostic result.

## What changed (package `phase2_v8_run3_recovery`)
| Change | Where |
|---|---|
| T5 `wo` weights kept in float32 when streaming PixArt's text encoder: the same as transformers' `_keep_in_fp32_modules` | `data/fgen.py` (`stream_load_t5`, `stream_load(keep_fp32=…)`) |
| Text-encoder dtypes recorded for every generator (`precision.text_encoders`); per-prompt embedding validity recorded; a non-finite embedding is rejected **before** generation (stage `text_encoding`); embedding cache versioned (`v2`, attempt-1 embeddings never reused) | `data/fgen.py` |
| R3-D23 CLIP semantic QC: calibrated, versioned, mode `flag` (records only) until you approve enforcement | `data/clip_qc.py`, `resources/clip_qc*.json`, `reports/CLIP_QC_CALIBRATION.md` |
| Attempt-1 preservation (checksum-verified against the laptop record) and a once-only, recorded PixArt reset | `data/recovery.py`, `resources/run3_attempt1_record.json` |
| GPU pilot notebook: P0 preservation cell; regeneration gate (preserved + diagnostic PASS + your visual confirmation); QC in G3/K; incomplete while the recovery is pending | `colab/Phase2_Run3_GPU_F2_Pilot.ipynb` |
| New diagnostic notebook | `colab/Phase2_Run3_GPU_PixArt_Diagnostic.ipynb` |

## Step 1. Upload (5 min)
1. Google Drive → **My Drive → AAWF**.
   * Delete the old `aawf_colab_package.zip` (and any `(1)` copies), then empty the **Bin**.
   * **Do not touch `phase2_store/run3_validation`.** The diagnostic verifies it against the laptop record before copying it.
2. Upload `.\dist\aawf_colab_package.zip`. Its sha256 is in `dist\aawf_colab_package.zip.sha256`.
3. You will need `.\colab\Phase2_Run3_GPU_PixArt_Diagnostic.ipynb`.

## Step 2. Run the diagnostic (about 20–30 min of T4 time)
1. https://colab.research.google.com → **File → Upload notebook** → `Phase2_Run3_GPU_PixArt_Diagnostic.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. No token is needed: PixArt is not gated. Do not edit any cell.
4. **Runtime → Run all**, and approve the Drive pop-up.
5. The last cell (V) will print `Not confirmed` on the first run. That is intended.

### Expected output
| Cell | You should see |
|---|---|
| 0 | `GPU: Tesla T4, 15360 MiB`; pip finishing |
| S | `tests_phase2 30/30 passed`; `tests_run3 35/35 passed`; `using package … phase2_v8…`; store write test `verified: True` |
| P0 | 16 × `preserved …`, then `attempt 1 preserved in run3_validation/evidence/attempt1 : {'copied + verified': 16}`. On a second run: `'already preserved (verified)': 16`. **If it stops with `PreserveMismatch`: stop and tell me.** |
| D1 | `downloaded {…}` (about 22 GB, about 4 min) |
| D2 | `attempt1_all_fp16  non-finite ≈49/60`; `fixed_wo_fp32  non-finite 0/60`; `cause check: {'old_loader_nonfinite_equals_attempt1_nonfinite_outputs': True, …}` |
| D3 | 3 lines (coco 279078, 261585, 395627) with `production {'finite': True, 'grey_std': …}`, latents finite, VAE fp16/fp32 PSNR |
| D4 | A sheet: each row = source photo, generated image, fp32-VAE decode. CLIP QC p per image; `criteria: {…}`; **`VERDICT: PASS`** or **`VERDICT: FAIL`** |
| V | `Not confirmed: PixArt will NOT be regenerated.` |

### Then
* **VERDICT: FAIL**, or the images look like noise: **stop**.
  * Send me `My Drive/AAWF/phase2_store/run3_validation/diagnostics/pixart_t5_fix/`. That folder has the report and all images.
  * I then investigate the VAE and the remaining model configuration. Nothing is regenerated.
* **VERDICT: PASS, and all 3 generated images clearly show their prompts:**
  1. Scroll to cell V and change `False` to `True`.
  2. Run **only that cell**. It should print `CONFIRMED`.
  3. Send me the `diagnostics/pixart_t5_fix/` folder (or a screenshot of the sheet plus `report.json`).
  4. **Wait for my review and your own approval** before Step 3.

## Expected resources (diagnostic)
| Item | Value | Basis |
|---|---|---|
| T4 time | about 20–30 min | Measured in attempt 1: PixArt download 3.6 min, T5 load + encode 1.9 min per loader (run twice), 4.6 s per image. Estimated: setup and tests 3–5 min, preservation 2–5 min |
| GPU memory peak | about 11.6 GB (fixed T5 loader) | Attempt 1 measured 9.6 GB with all-fp16; the fix adds about 2.0 GB (1.0 B `wo` parameters in fp32). Within the T4's 15 GB |
| System RAM peak | about 7.5 GB of 12.7 GB | Measured in attempt 1 (T5 streaming) |
| VM disk | about 22 GB | Measured: PixArt local files 21.8 GB |
| Drive, new data | about 300 MB evidence copy + about 5 MB diagnostics | Attempt-1 store is 294 MB |

## Step 3 (only after you approve the diagnostic): regenerate PixArt
1. Open `colab/Phase2_Run3_GPU_F2_Pilot.ipynb` (re-upload the new version) → T4 → **Run all**.
   * The `HF_TOKEN` secret stays as before.
2. Expected:
   * P0: `already preserved (verified): 16`.
   * R: `pixart_sigma_512 regeneration: {'status': 'reset', 'attempt1_made': 11, 'attempt1_rejects': 49}`.
   * G2: SDXL and SD3.5 `ok (done earlier)`; PixArt regenerated (60 prompts).
   * FLUX is retried. It succeeds only if the licence is now accepted on the token's account; otherwise the failure is recorded again, and FLUX is never replaced.
3. Without a PASS verdict and your confirmation, PixArt is left unchanged. Z then says NOT COMPLETE (`recovery pending`).
4. On Drive, only PixArt's two archives and the GPU state file are replaced. Their attempt-1 versions stay in `evidence/attempt1/`. SDXL, SD3.5 and source archives are not rewritten.

## Not done in this step
* No full dataset generation.
* No Phase 3 training.
* No change to the frozen split, labels, source assignments, generator selection or existing thresholds.
* FLUX is not replaced.
