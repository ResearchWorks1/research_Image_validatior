# Phase 2 run 3: FLUX crash recovery (R3-D24), PROPOSED

**Status: proposed on 2026-11-23. Not approved, and nothing has run on a GPU.**
* Nothing on Drive changes until you run the steps below.
* The approved v8 package and notebooks are unchanged:
  * `dist\aawf_colab_package.zip` (sha256 `132dab01…`)
  * `colab\*.ipynb`

## What is proposed (package `phase2_v9_run3_flux_t5_stream`)
| | |
|---|---|
| Package | `dist\v9_proposed\aawf_colab_package.zip`, sha256 `85245ddce9d2e8b4747abfb2e32d079bec8d086833f978b9ade348fff999d2ab` (58 files; tests 30 + 38) |
| Notebooks | `colab\v9_proposed\` (GPU pilot, CPU pilot, PixArt diagnostic, all rebuilt for v9) |
| Colab scripts | `colab\v9_proposed\run3_pre_flux_snapshot.py`, `run3_record_r3d24_approval.py`, `run3_flux_resume_check.py` |
| Files changed vs v8 | `data/fgen.py`, `data/recovery.py`, `data/resources/run3_decisions.json` (adds R3-D24), `tests_run3.py`. No files added or removed |

**The change.**
* FLUX's T5-XXL text encoder is now loaded tensor by tensor straight to the GPU (`fgen.stream_load_t5`), the loader already used for PixArt.
* Before, it was converted from bf16 to fp16 in CPU RAM by `from_pretrained`, which needs about 11.5 GB.
* The dtypes are the same: fp16, with `wo` in fp32.
* Unchanged: prompts, seeds, 4 steps, guidance 0, max_sequence_length 256, resolution, 4-bit (NF4) transformer (R3-D15) and fp16 (R3-D16).

**Retrying a crashed stage now needs all three of these:**
1. `RETRY_CRASHED = True`, which you set by hand.
2. Decision R3-D24 in the package.
3. Your approval record on Drive (`run3_validation/decisions/R3-D24_approval.json`), bound to this package's sha256.

The crash stays in the stage history. Every retry decision is logged in `reports/crash_retries.json` and in the K report.

## Steps (only after you approve R3-D24)
1. **Drive.** In **My Drive → AAWF**:
   * delete the v8 `aawf_colab_package.zip` and empty the Bin; the laptop keeps its own copy;
   * upload `dist\v9_proposed\aawf_colab_package.zip`.

   Do not touch `phase2_store`.
2. **Snapshot** (new Colab notebook, CPU runtime). Paste `run3_pre_flux_snapshot.py` and run it.
   * Expected: 16 × `copied + verified`, then `SNAPSHOT COMPLETE: 16/16 files`.
   * It adds files only under `evidence/pre_flux_retry/`.
3. **Record your approval** (same notebook). Paste `run3_record_r3d24_approval.py`.
   * Set `EXPECTED_PACKAGE_SHA256 = "85245ddce9d2e8b4747abfb2e32d079bec8d086833f978b9ade348fff999d2ab"` and `I_APPROVE_R3_D24 = True`, then run.
   * Expected: `RECORDED: …/decisions/R3-D24_approval.json`.
   * If the zip on Drive has a different sha256, it is refused.
4. **Pre-flight check** (read-only). Paste `run3_flux_resume_check.py` with `MODE = "check"`.
   * Expected: all `OK`, then `READY FOR THE FLUX-ONLY RESUME (set RETRY_CRASHED = True in Settings for this run)`.
5. **GPU run.** Upload `colab\v9_proposed\Phase2_Run3_GPU_F2_Pilot.ipynb` and choose a T4. The `HF_TOKEN` secret needs notebook access.
   * In the **Settings** cell, change `RETRY_CRASHED = False` to `True`. This is your edit, for this run only.
   * **Runtime → Run all.** Keep the **Resources** panel (RAM) open.

   | Cell | Expected |
   |---|---|
   | S | `tests_phase2 30/30 passed`, `tests_run3 38/38 passed`. This runs the route-equivalence tests on Colab's own transformers version; any difference stops here |
   | P0 | `already preserved (verified): 16` |
   | Restore | No `will be recomputed` lines |
   | R | `pixart_sigma_512 regeneration: {'status': 'already reset', …}` |
   | G2 | SDXL, PixArt and SD3.5 `ok (done earlier)`. Then `flux1_schnell RETRYING a stage that crashed in a previous session: R3-D24 approved …`, `downloaded`, `encoded 60 prompts … validity {… 'non_finite': 0 …}`, `denoiser loaded`, units 0–5, then `flux1_schnell -> ok` |
   | Z | `GPU PILOT COMPLETE` |

   **If it crashes again:**
   * do not rerun;
   * set `RETRY_CRASHED` back to `False`;
   * send the crash message, the last lines printed by G2, and **Runtime → View runtime logs**.

   The approval stays valid for this package, so a rerun with `True` would retry again.
6. **After the run** (read-only). Run `run3_flux_resume_check.py` with `MODE = "after"`.
   * Expected: `FLUX RESUME VERIFIED`. That means non-FLUX archives and batch records are byte-identical to the snapshot, FLUX has 6/6 units and its archives, and `run_complete` is present.

## Expected resources (estimates; FLUX has never run)
* **T4 time:** 35–60 min.
  * PixArt's identical T5 load and encode took 1.9 min.
  * FLUX download is about 34 GB, 6 min.
  * 60 images at about 6–15 s each.
* **GPU:** about 12 GB while encoding; about 8–10 GB while generating.
* **System RAM while encoding:** about 7.5 GB, measured with this loader for PixArt's T5-XXL. Not measured for FLUX.

## Not done
* No change to the frozen split, source assignments, labels, thresholds, R3-D23 (record-only) or the completed generators' archives and batch records.
* No full generation; no Phase 3 training.
