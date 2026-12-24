# Phase 2 run 3: FLUX VAE-decode fix and one-time FLUX regeneration (R3-D25), PROPOSED

**Status: proposed on 2026-11-24. Not approved; nothing has run on a GPU, nothing on Drive has changed.**
* v8 (`dist\aawf_colab_package.zip` `132dab01…`, `colab\*.ipynb`) and v9 (`dist\v9_proposed\` `85245ddc…`, `colab\v9_proposed\`) are unchanged.
* The v9 builder scripts are kept in `tools\archive_v9\`.

## What went wrong in v9
**What happened.**
* R3-D24 worked: the run got through prompt encoding with no crash. T5 route `stream`, 60 encodings, 0 non-finite, 6.54 GB RAM peak.
* Then every FLUX image failed at the very end:
  `RuntimeError: Input type (c10::Half) and bias type (float) should be the same` (60/60).

**Why.**
* The transformer computes in fp16 and the VAE is fp32, on purpose.
* diffusers 0.42.1 `FluxPipeline` moves the latents to the VAE's *device* but not to its *dtype*.

**Why it was reported as OK.**
* The failures were recorded as rejects, so G2 ended `ok` with 0 images and no VAE-control pairs.
* L skipped the empty folders silently.
* Only the completion check noticed.

## What is proposed (package `phase2_v10_run3_flux_vae_dtype`)
| | |
|---|---|
| Package | `dist\v10_proposed\aawf_colab_package.zip`, sha256 `da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212` (58 files; tests 30 + 43) |
| Notebooks | `colab\v10_proposed\`: GPU pilot, CPU pilot, PixArt diagnostic (rebuilt, unchanged), **new FLUX diagnostic** |
| Colab scripts | `colab\v10_proposed\run3_post_v9_flux_snapshot.py`, `run3_record_r3d25_approval.py`, `run3_flux_v10_check.py` |
| Package files changed vs v9 | `data/fgen.py`, `data/recovery.py`, `data/resources/run3_decisions.json` (R3-D24 marked approved/executed; R3-D25 added), `tests_run3.py` (+5 tests). No files added or removed |

1. **Decode fix (`FluxBackend.generate` / `decode_latents`).**
   * The pipeline runs to latents. The pipeline's own decode steps are then repeated (unpack, `/scaling_factor + shift_factor`, `vae.decode`, postprocess), with one change: the latents are cast to the VAE's dtype (fp32) first.
   * Unchanged: the VAE (fp32), NF4 transformer, fp16 compute, R3-D24 T5, prompts, seeds, 4 steps, guidance 0, max_sequence_length 256 and resolution.
2. **No silent success.**
   * A generator with 0 accepted images ends G2 with `NoAcceptedImages`. This also applies if its units were finished earlier, and it is checked before any download.
   * If a run's first unit makes 0 images and every attempt fails with the same exception, the remaining units are not attempted (`SystematicGenerationFailure`). The rejects are still recorded.
   * Measurements of a failed run are kept.
   * K reports `accepted_at_generation_by_generator` and `generators_without_accepted_images`.
   * L lists every archive it could not make and ends with an error.
   * No threshold or rejection rule changed.
3. **One-time FLUX reset**, in the GPU notebook's recovery cell. It happens only if all of these hold:
   * the stored state still shows the v9 result (6/6 units, 0 accepted, 60 rejects);
   * the v9 records are preserved and verified;
   * the FLUX diagnostic says PASS;
   * you confirmed its images, and the confirmation is bound to that exact report;
   * your R3-D25 approval is bound to this package's sha256.

   The reset is recorded once, next to PixArt's, in `reports/regenerations.json`. That record holds the v9 outcome and measurements.
4. **Crash gate made precise.**
   * A stage whose *latest* attempt crashed still needs a crash decision for this package. v10 has none, so it does not retry a crash.
   * The old FLUX crash (v8) is covered by the approved R3-D25 reset.
5. **Download size (the 101 GB).** Nothing extra was downloaded:
   * 101,173,598,185 bytes ≈ 3 × 33,725,923,002 bytes, which is exactly the allowed files. The 23.8 GB single-file checkpoint and `ae.safetensors` are not downloaded.
   * Recent `huggingface_hub` versions keep each large file once in a shared store (`<cache>/blobs/`), with two symlinks to it (`blobs/<etag>` and `snapshots/…`).
   * The old byte counter followed the symlinks.
   * v10 counts each physical file once. Model-cache deletion now also removes the shared-store copy, which v9 left on the VM disk.
   * The FLUX diagnostic records both counts on the real cache.

## Steps (only after you approve R3-D25)
1. **Drive.** In **My Drive → AAWF**:
   * delete the v9 `aawf_colab_package.zip` and empty the Bin; the laptop keeps its own copy;
   * upload `dist\v10_proposed\aawf_colab_package.zip`.

   Do not touch `phase2_store`.
2. **Preserve the v9 FLUX records** (new Colab notebook, CPU runtime). Paste `run3_post_v9_flux_snapshot.py` and run it.
   * Expected: all preconditions `OK`, then `V9 FLUX RECORDS PRESERVED: 5 files`.
   * The 5 files are work_state_gpu.tar, work_state_gpu.prev.tar, the 60 rejects, the unit records and the measurements.
   * It only adds `evidence/flux_v9_attempt/`.
3. **FLUX diagnostic** (GPU, T4). Upload `colab\v10_proposed\Phase2_Run3_GPU_FLUX_Diagnostic.ipynb`. The `HF_TOKEN` secret needs notebook access. **Runtime → Run all.**

   | Cell | Expected |
   |---|---|
   | S | `tests_phase2 30/30 passed`, `tests_run3 43/43 passed` |
   | D1 | `bytes_downloaded` about 33.7e9; `cache_bytes_counted_like_v9` about 3× that |
   | D2 | `non_finite: 0`, route `stream` |
   | D3 | each image: v9 path `RuntimeError: Input type (c10::Half)…`, v10 `finite: True`, pilot rules `accepted: True`, VAE control PSNR ≥ 20 dB |
   | D4 | `VERDICT: PASS` and the sheet (source / FLUX / VAE control) |

   Look at the sheet.
   * **Only if all three FLUX images clearly show their prompts:** set `I_CONFIRM_THE_3_IMAGES_SHOW_THEIR_PROMPTS = True` in cell V and run it.
   * Otherwise stop and send me the output.
4. **Record your approval** (CPU notebook). Paste `run3_record_r3d25_approval.py`.
   * Set `EXPECTED_PACKAGE_SHA256 = "da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212"` and `I_APPROVE_R3_D25 = True`, then run.
   * Expected: `RECORDED: …/decisions/R3-D25_approval.json`.
5. **Pre-flight check** (read-only). Paste `run3_flux_v10_check.py` with `MODE = "check"`.
   * Expected: all `OK`, then `READY FOR THE ONE-TIME FLUX RESET AND REGENERATION (R3-D25)`.
6. **GPU run.** Upload `colab\v10_proposed\Phase2_Run3_GPU_F2_Pilot.ipynb` and choose a T4. **Leave `RETRY_CRASHED = False`.** **Runtime → Run all.**

   | Cell | Expected |
   |---|---|
   | S | 30/30 and 43/43 |
   | P0 | `already preserved (verified): 16` |
   | Settings / R | `approval records on the store: ['R3-D24', 'R3-D25']`; PixArt `already reset`; `flux1_schnell R3-D25 reset: {'status': 'reset', 'v9_attempt_made': 0, 'v9_attempt_rejects': 60, 'decision': 'R3-D25'}` |
   | G2 | SDXL, PixArt and SD3.5 `ok (done earlier)`; FLUX downloaded, `encoded 60 prompts`, `denoiser loaded`, units 0–5 with images, VAE control, `flux1_schnell -> ok` |
   | K | `generators_without_accepted_images: []` |
   | Z | `GPU PILOT COMPLETE` |

   **If FLUX fails again** (for example `SystematicGenerationFailure` after unit 0):
   * do not rerun;
   * send me the G2 output.

   The reset will not repeat.
7. **After the run** (read-only). Run `run3_flux_v10_check.py` with `MODE = "after"`.
   * Expected: `FLUX REGENERATION VERIFIED`.
   * The FLUX archives are checked member by member against their manifests, with 3 files per accepted image and 2 per VAE-control image.
   * Non-FLUX archives and batch records must be byte-identical to the pre-FLUX snapshot, and `run_complete` must be present.

## Expected resources (estimates)
* **FLUX diagnostic:** about 15–25 min of T4 time (download about 33.7 GB, T5 load and encode, 3 × 2 generations, CLIP).
* **GPU pilot (FLUX only):** about 25–35 min. The v9 FLUX stage took 19.8 min including download, encode and 60 four-step generations (which failed only at decode). Add the 60 decodes, VAE control, checks and archives.
* **Memory (measured in v9):** encode RAM 6.54 GB, VRAM 11.85 GB; denoiser load RAM 8.27 GB, VRAM 6.54 GB. The fp32 decode adds VAE activations at the image size (the same as the VAE control in every earlier generator).

## Not done
* No change to the frozen split, source assignments, labels, prompts, seeds, thresholds, resolution, R3-D23 (record-only) or the completed generators' archives and batch records.
* No full generation; no Phase 3 training.
