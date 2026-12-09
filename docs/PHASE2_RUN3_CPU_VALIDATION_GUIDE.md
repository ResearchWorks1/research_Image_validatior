# Phase 2 run 3: CPU scientific validation of the F2 pilot

> **Public clone note:** This is a historical runbook for the original research
> environment. The referenced Colab package, generated manifests, and prior
> Drive data are not included. See [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md)
> before attempting a run.

**Written 2026-11-24, after the v10 GPU pilot completed (R3-D25).**
* Nothing in this step generates images, resets a generator, or changes a split, label, prompt, seed, threshold, resolution or the frozen test split.
* No Phase 3 training.

## What you need
| Item | Value |
|---|---|
| Notebook | `.\colab\v10_proposed\Phase2_Run3_CPU_Pilot.ipynb` |
| Runtime | **CPU** (standard, free). Not GPU: nothing here needs one, and a CPU runtime saves your T4 quota. About 12.7 GB RAM. |
| Package | `aawf_colab_package.zip` v10 (`phase2_v10_run3_flux_vae_dtype`, sha256 `da29f93c7cb8d68c51f0fefa7e70eb688c268cb51935d7f2430a9f26df184212`), already in My Drive → AAWF. Do not upload another version. |
| Settings | None to change. `RUN_ID = "run3_validation"`, `PILOT_ONLY = True` and `FAIL_INJECTION = None` are fixed. |
| HF token | Not needed: no gated model is used. |
| Time | About 45–75 min, mostly the TGIF re-download in stage A. |

Do **not** use `colab\Phase2_Run3_CPU_Pilot.ipynb` (v8): it looks for the v8 package and stops at cell S.

**What the CPU notebook writes to `phase2_store/run3_validation/`:**
* `work_state_cpu.tar` (its own state file);
* `datasets/sd1_coco_val_evidence.*`;
* `datasets/f2_pilot_e2.*`, only if E2 is identified.

It reads `run2_clean` and the GPU outputs and never writes to them.

## Steps
1. **Optional: confirm the after-check** (CPU runtime, read-only). Paste the updated `colab\v10_proposed\run3_flux_v10_check.py` and set `MODE = "after"` on line 13 (the code line, not the text at the top).
   * Expected: the first line `=== MODE = 'after' ===`, then `[MODE 'after': 16/16 checks OK]` and `FLUX REGENERATION VERIFIED`.
2. **Counts from the stored manifests** (same CPU runtime, read-only). Paste `colab\v10_proposed\run3_f2_counts.py` and run it.
   * Send me its output.
   * Expected TOTALS: accepted at generation 233; source_relation rejects 3; ELIGIBLE F 230; training-generator pool 175; FLUX 55.
   * All 5 CONSISTENCY lines should say OK.
3. **CPU notebook.**
   * https://colab.research.google.com → File → Upload notebook → the v10 `Phase2_Run3_CPU_Pilot.ipynb`.
   * Runtime → Change runtime type → **CPU** → Save.
   * **Runtime → Run all**, and approve Drive.
   * If the runtime disconnects, Run all again: finished stages are skipped (state in `work_state_cpu.tar`).
4. **Send the results.**
   * In Drive, download **My Drive → AAWF → phase2_store → run3_validation**.
   * Put the zip(s) in `.\data\incoming\`.
   * I import them with checksum verification and write the pilot validation report from the files, not from screenshots.
   * Send it even if Z says NOT COMPLETE: `stage_status.json` records why.

## Stages: what each checks and what you should see
| Stage | What it does | Expected output |
|---|---|---|
| S | Mounts Drive, checks package checksums, runs both test suites, store write test | `tests_phase2 30/30`, `tests_run3 43/43`, `store write test: … verified` |
| R | Copies run 2's TGIF pairing, non-AI, fallback and OpenSDI-scan units in as *seeded* units, so nothing is recomputed; restores run 2's derived archives. Read-only on `run2_clean`. | `seeded: {'pair': 12, 'nonai': 3, 'nonai_fallback': 1, 'opensdi_scan': 122}` (about); restored counts |
| A | Re-downloads the TGIF pilot subset (raw files were never archived), then checks every seeded row's file exists | `TGIF rows: …`, MB/s rates; no missing files |
| F2 | Restores the GPU pilot archives from Drive; reads the GPU **eligible** manifest and VAE-control manifest; checks every file exists | `GPU run complete: True`; F rows SDXL 60, PixArt 59, SD3.5 56, FLUX 55 (each with the same number of A rows); `VAE control: 233` |
| SD1 | Compares about 40 TGIF originals with the same COCO val2017 files under candidate resize and encode transforms, to find how TGIF made its originals (→ encoding policy E2) | Fit table, then `E2 spec: …` or `NOT IDENTIFIED`. Both are valid results. |
| H3 | Shortcut probes (see below) | `F GATE (pooled, E1, matched): {probe_auc, ci95, point_status, …}`; per-generator AUCs with CIs; SDXL downscaled vs crop-only; `FLUX (held out, exploratory only)`; source-domain AUCs |
| I2 | LaMa v2: reference check with the corrected conventions (L1); 20 TGIF validation examples, ONNX vs independent TorchScript (L2); old convention as a control (L3) | `L1 … dB`, `L2: {'n_examples': 20, 'passed': …}`, `LaMa validation passed: …` |
| FB2 | Run 2's D2 fallback edits screened as **training candidates only** | About `{'candidate': 7, …}` |
| J | Leakage: F2 photos vs every held-out set (TGIF, CocoGlide, SuSy, OpenSDI), groups in more than one split, F2 groups inside TGIF, exact pixel duplicates | `… 'ok': True` |
| K | Writes `run3_pilot_report.json` and `run3_pilot_manifest.jsonl` | `report written` |
| L / Z | Archives, then the completion check against the copy on Drive | **`CPU PILOT COMPLETE`** |

A FAIL in H3 or I2 is a **measurement**, not a malfunction. The notebook records it and continues.

## Outputs (inside `work_state_cpu.tar`)
| Kind | Files |
|---|---|
| Reports | `reports/run2_reuse.json`, `tgif_fetch_rates.json`, `tgif_processing_fit.json`, **`f2_shortcuts_pilot.json`**, `lama_reference_v2.json`, `lama_multi_example_check.json`, `f2_leakage.json`, **`run3_pilot_report.json`**, `backup_index_cpu.json`, `stage_status.json`, `run_complete.json` (or `run_incomplete.json`) |
| Manifests | `manifests/f2_pilot_manifest.jsonl` (copy of the GPU eligible manifest), `run3_pilot_manifest.jsonl`, `fallback_training_candidates.jsonl`, `f2_e2_rows.jsonl` (only if E2 is identified) |
| Archives | `datasets/sd1_coco_val_evidence.tar` + manifest; `datasets/f2_pilot_e2.tar` + manifest (only if E2 is identified) |

## Scientific acceptance criteria
| # | Criterion | Rule | Status of the rule |
|---|---|---|---|
| 1 | Integrity | Tests pass; GPU run complete; no missing files; counts equal the counts script | must hold |
| 2 | **F shortcut gate** | `gate_pooled_E1.matched.probe_auc` ≤ **0.65** (point estimate), training generators pooled | approved, unchanged. **The pilot result is exploratory (R3-D21)**; the decision-grade gate runs later on non-pilot photos |
| 3 | Leakage | `f2_leakage.ok == True` | must hold |
| 4 | LaMa | L1 ≥ 30 dB and every L2 example ≥ 30 dB | approved threshold. LaMa stays excluded in this pilot either way |
| 5 | Fallback edits | Training candidates only, never evaluation | approved |
| 6 | E2 | Identified or not identified | both valid (feeds R3-D7) |
| 7 | Source domain | Reported only | **no threshold: BLOCKED (R3-D11)** |
| 8 | Metadata | Single-feature AUC ≥ 0.70 warns, ≥ 0.90 is critical | reported flags |
| 9 | Completion | `CPU PILOT COMPLETE` | must hold |

## Reading the shortcut results (H3, `f2_shortcuts_pilot.json`)
**What the probe is.** A logistic regression on 10 simple image statistics, scored out of fold with 5 folds grouped by source photo. It asks whether a trivial model can tell F2 from **its own source photo**. It is a dataset-shortcut diagnostic, not an AI detector. Full method: `docs/SHORTCUT_PROBE_METHOD.md`.

**The gate.**
* Pool: 175 eligible pairs (350 images) from SDXL, PixArt-Σ and SD3.5. The CI is about ±0.05.
* AUC ≤ 0.65 → PASS.
* `ci_includes_gate: true` means the pilot cannot settle PASS or FAIL at this size.
* Run 2's old class F failed at 0.863, driven by `hf_ratio`. F2 was built to remove that cue by using the same source photo and the source's own JPEG tables.

**What else to read:**
* **Per generator** (about 55–60 pairs each, CI about ±0.09): which generator carries a cue.
* **Single-feature AUCs** (`max(AUC, 1−AUC)`): *which* statistic separates. `hf_ratio` or sharpness points to resampling or the decoder; JPEG grid strength points to encoding; colour points to tone or saturation.
* **Transfer matrix:** a high off-diagonal AUC means a cue shared across generators; a low one means generator-specific cues.
* **`sdxl_resampling_investigation` (R3-D17):** if the downscaled SDXL images separate clearly more than the crop-only versions, the ×0.625 downscale adds its own cue.
* **`hf_ratio_median_raw_by_group`:** each generator against the source photos, on the statistic that failed run 2.
* **`metadata_E1`:** size, format and bytes cues. F2 is written at source size with the source's JPEG tables, so these should be near 0.5.
* **`heldout_generator_exploratory` (FLUX):** `flux_vs_own_source_matched`, and a probe fitted on the training generators scored on FLUX. **Exploratory only:** never used for any decision (user, 2026-11-21). Confounders: NF4 and fp16 on a T4.
* **`source_domain_matched`:** COCO-train sources vs TGIF photos. A high AUC means the two photo sources differ in processing. No threshold (R3-D11).

## Reading the VAE controls
* **What they are:** each eligible source photo encoded and decoded by the generator's own VAE, with no generation, then E1-encoded like F2. In H3: `vae_control_matched`, per training generator, VAE round trip vs original.
* **If the VAE control separates about as well as F2:** the decoder is a **possible** cause of the cue. That is evidence, not proof (R3-D8); the threshold stays 0.65.
* **If the VAE control is near 0.5 and F2 separates:** the cue comes from generation itself, not the decoder.
* **If both are near 0.5:** no simple-statistic cue is present.
* **What is included:** only VAE rows whose source photo is still eligible: SDXL 60, PixArt 59, SD3.5 56. FLUX's 56 VAE rows are archived, but this notebook does not analyse them; FLUX stays outside every decision.
* **The diagnostic's ≥ 20 dB VAE sanity bound** applied to the 3-image FLUX diagnostic only. It is not a criterion here.

## Reading CLIP QC (R3-D23)
* **What it measures:** for each F image, a permutation p-value of its CLIP text-image similarity against 1,000 frozen reference captions, with alpha 0.01. The test asks whether the image matches its own prompt better than random captions.
* **Where it was computed:** in GPU stage G3. The CPU notebook does not recompute it. Results:
  * the K report, `clip_qc`: `n_by_generator`, `fail_by_generator`, `flagged_not_rejected`;
  * each F row's `clip_qc_*` fields;
  * the review sheets `reviews/f2/*__qc_review.jpg` inside `work_state_gpu.tar`, the 3 lowest-matching pairs per generator.
* **Mode `flag` (record-only, unchanged):** flagged images **stay eligible**. A flag means "look at it", not "reject it".
* **How to read the fail rate:**
  * a high fail rate for one generator suggests prompt-adherence problems for that generator;
  * flags on images that clearly show their prompt suggest the test is too strict for COCO-style captions.
* Enforcement or a different alpha needs your separate approval.

## Remaining blockers before Phase 3 (training)
1. **This CPU validation** has not run yet, and its results have not been imported and checked on the laptop.
2. **The pilot gate is exploratory (R3-D21).** The decision-grade gate needs the full F2 training split, without the pilot groups.
   * That needs **checkpoint CP2**: your approval of full F2 generation (4,200 training-generator photos and 600 FLUX photos).
   * It also needs a storage and time plan for free Colab and Drive. FLUX alone downloads 33.7 GB per session.
3. **Open decisions:**
   * R3-D7: encoding policy E1 vs E2;
   * R3-D8: what to do if the gate fails and the VAE control explains the cue;
   * R3-D11: source-domain threshold;
   * R3-D17: SDXL downscaling;
   * R3-D23: CLIP QC alpha and enforcement.
   * The handling of training generators' `testing_candidate` rows is pending; they are never part of the frozen test split.
4. **LaMa** stays excluded until L1 and L2 both pass the 30 dB threshold.
5. **Run 2's class F** failed the gate at 0.863. Phase 3 needs a class F that passes on decision-grade data.
6. **Final evaluation rule:** FLUX evaluation must use FLUX photos outside the pilot (selection ranks ≥ 60).
