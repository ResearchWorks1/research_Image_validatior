# Phase 2 run 3: what each new module does (study guide)

All code is in `ai_detection_module/` and is packaged into `dist/aawf_colab_package.zip` (version `phase2_v7_run3`).
Tests: `ai_detection_module/tests_run3.py` (29) and `tests_phase2.py` (30, unchanged).

## How the pieces fit
```
laptop:  fgen_select ──► resources/f2_selection.json (who / what / how, fixed in advance)
GPU nb:  fgen (generate, E1 encode, VAE control) ─► fgen_checks (derivation + semantics) ─► manifests + archives on Drive
CPU nb:  reuse run 2 ─► tgif_processing (SD1/E2) ─► probe (gate + CIs + transfer) ─► lama v2 ─► policy (fallback, D5)
both:    runguard (stage records, completion check) + remote/backup (Drive sync, archives)
```
**Contribution to AAWF, in one sentence:** these modules produce a *fully AI-generated* class whose only systematic difference from its
paired authentic photos is meant to be the generation itself, measure how far that holds, and make every result reproducible and auditable.
That is what the AAWF fusion needs before an "AI-generated" output can be trusted.

---------------------------------------------------------------------------------------------------------------------------------
## 1. `data/fgen_select.py`: which photos, prompts, generators, seeds and splits
| | |
|---|---|
| **Purpose** | Decide, before any GPU time, exactly what will be generated, so the selection cannot be tuned after seeing results |
| **Method** | COCO train2017 photos with captions, minus every held-out id: TGIF, CocoGlide, SuSy, OpenSDI test/train entire, and every number in the OpenSDI scan. Ordered by `sha256(salt\|order\|id)`. First 4,200 → one training generator each (hash mod 3); next 600 → FLUX (held out). Split by hash of the photo id: 70/15/15. Prompt = 1 of the photo's 5 captions (hash). Seed = hash. Pilot = first 60 per generator |
| **Inputs** | `captions_train2017.json` (fetched by HTTP range from the official zip, CRC32-verified), OpenSDI index, external id lists |
| **Outputs** | `resources/f2_selection.json`: 4,800 rows (240 pilot) with prompt, caption index, seed, split, source URL, licence |
| **Validated by** | tests (determinism, exclusion, one generator per photo, splits); notebook J (0 overlap with every held-out set) |
| **For AAWF** | Photo-level isolation: no source photo can appear in two splits or in any external test set |

## 2. `data/fgen.py`: generation on a free T4
| | |
|---|---|
| **Purpose** | Generate F2 images reproducibly, within 16 GB VRAM / 12.7 GB RAM, recording everything needed to reproduce or audit them |
| **Method** | Models pinned to exact Hugging Face commits. **Encode → free → generate:** all prompts are encoded and saved, the text encoders deleted, then the denoiser loaded. **Streamed loading** (`stream_load`): weights are moved tensor by tensor (PixArt's 10 GB fp32 T5 shards; FLUX's 10 GB shards, quantised to NF4 on the way). **Size policy:** generate at the source photo's size (SDXL at ~0.79 MP, then INTER_AREA downscale; recorded). **E1:** the JPEG uses the **source photo's own quantisation tables and subsampling** |
| **Inputs** | selection rows, source photos, model weights |
| **Outputs** | per image: native PNG, source-size PNG (research master), E1 JPEG; F and A rows (repo, commit, prompt, seed, steps, guidance, sizes, crop/resize, dtype, versions, GPU, seconds, sha256); VAE-control images; per-model measurements |
| **Validated by** | `e1_qtables_match` per image; **non-finite outputs** caught before the uint8 conversion (R3-D16) and the actual dtype of every component recorded (`precision_by_model`); near-uniform output rejected (grey std < 2: black or NaN images); greyscale sources rejected (colour shortcut); every failure recorded (never silently dropped) |
| **Measured in the pilot** | VRAM peak (allocated/reserved), process RAM peak, minimum free RAM, download bytes and MB/s, seconds per image, disk used, cache freed |
| **For AAWF** | Supplies the "fully AI" class with provenance that can be cited, plus FLUX images as an unseen-generator test |

## 3. `data/fgen_checks.py`: is it really generated, and about the same content?
| | |
|---|---|
| **Purpose** | (a) rule out images that are *derived* from their source (img2img-like); (b) measure semantic similarity, which is intended because the prompt is the photo's caption |
| **Method** | Structure: NCC on 64×64 grey (**approved rule: ≥ 0.60 → reject**), SSIM on 256×256, 63-bit pHash distance. Semantics: CLIP ViT-B/32 image-image and text-image cosine. **Baselines:** every metric is also computed for random mismatched pairs (a derangement), so "high" means "higher than chance" |
| **Outputs** | per-pair metrics, summaries per generator, derivation rejects, side-by-side review sheets for the 10 most structurally similar pairs |
| **Reading it** | high CLIP image similarity with low NCC/SSIM is expected (same scene, independently drawn). High NCC/SSIM is suspicious and is rejected or reviewed |
| **For AAWF** | Makes sure "fully AI" really is fully generated, and documents the content match that keeps semantics from becoming a shortcut |

## 4. `data/probe.py` (extended): shortcut statistics with uncertainty
| | |
|---|---|
| **Purpose** | The class F gate (≤ 0.65, unchanged), now with 95 % CIs, per-generator results and a cross-generator transfer matrix |
| **Method** | see `docs/SHORTCUT_PROBE_METHOD.md`: logistic regression on 10 statistics, GroupKFold by photo, out-of-fold AUC, bootstrap over photos |
| **For AAWF** | Prevents training a detector on dataset traces; quantifies how sure each conclusion is |

## 5. `data/tgif_processing.py`: SD1 / E2 (source-domain shortcut)
| | |
|---|---|
| **Purpose** | Run 2 found COCO-train photos separable from TGIF originals (0.76). This module identifies TGIF's own processing (resize/interpolation/crop/PNG), so it can be applied to F2 and its sources alike (E2) |
| **Method** | For ~40 TGIF originals and the same COCO val2017 files: try every interpolation (PIL and OpenCV) × long-side or square (squash/crop) transform; PSNR against the TGIF file. "Identified" only if one candidate wins ≥ 60 % of pairs and leads by ≥ 1 dB; otherwise E2 is **not used** and that is reported |
| **Outputs** | `tgif_processing_fit.json`; E2 images if identified |
| **For AAWF** | Separates "AI-generated" from "came from a different dataset pipeline", the most common way detectors fail on new data |

## 6. `data/lama.py` (extended): LaMa correction and independent validation
| | |
|---|---|
| **Purpose** | Fix the I/O convention (BGR, 15-px mask dilation) found in run 2, and verify it on more than one image |
| **Method** | Conventions are explicit (`CONV_RUN12` = old, `CONV_RUN3` = new). L1: model-card reference, full-image PSNR **≥ 30 dB** (approved) + inside/outside-mask PSNR. L2: 20 TGIF *validation* windows, compared against IOPaint's TorchScript big-lama (independent export of the same weights, MD5-verified); **at least 20 examples, every one ≥ 30 dB full-frame**; inside-mask agreement reported. L3: the old convention on the same inputs must be worse |
| **Outputs** | `lama_reference_v2.json`, `lama_multi_example_check.json` (run-1/2 files untouched) |
| **For AAWF** | LaMa is a learned (non-diffusion) inpainter used only for external testing. It may be used only once its implementation is shown to be correct |

## 7. `data/runguard.py`: stage records and completion check (Task 3)
| | |
|---|---|
| **Purpose** | Make a failed or interrupted stage impossible to miss (run 2's stage K failed silently) |
| **Method** | `with G.stage(name)` writes `stage_status.json` (ok / error + traceback / interrupted / crashed_previous_session), syncs at start **and** end (even on error), and checks the stage's required outputs exist and parse. `require()` stops later stages. `completion_check()` downloads the **stored** state tar, verifies its checksum and that every required file is inside, checks archives, then writes `run_complete.json` |
| **For AAWF** | Every result can be traced to a complete, verified run |

## 8. `data/policy.py` (extended): TGIF-D5, T1, fallback candidates
* **`d5_select` (TGIF-D5: TGIF variation selection, not the F2 generator assignment F2-D5):** per (original, mask, variant), the stored training variation is `sha256(aawf_d5|orig|mask|variant) mod 3`; if that variation was rejected, the next valid one is used. All three are still validated and recorded. Training split only.
* **`t1_sample`:** 400 training photos, stratified by category, ordered by hash, always keeping the 178 pilot photos.
* **`fallback_training_candidates`:** a D2 fallback edit becomes a *training candidate* only if all of these hold:
  * it is in the training split;
  * its photo is not in validation or test;
  * it has the same original and mask as its matched P edits;
  * its quality is not below run 1's accepted non-AI minimum;
  * it has no pixel duplicate;
  * it is present in the archive.
  It keeps `fallback_set`, so it stays distinguishable.
  **Result on run 2's data: 7 of 29 qualify; the other 22 belong to validation or test photos.**

## 9. Smaller changes
* `remote.WorkSync(state_name=...)`: separate stored states for the GPU and CPU notebooks.
* `progress.gather_done()`: rows only from units that are done (a lost unit's stale rows are ignored).
* `tgif_fetch.fetch(photo_ids=...)`: photo-level filter for T1, plus a log of bytes streamed and MB/s.
* `tools/build_run3_resources.py`, `tools/build_run3_notebooks.py`, `tools/make_colab_package.py`: build the selection and model resources, the two notebooks, and the package (with per-file sha256 and expected test counts).

## 10. Rules added on 2026-11-21 (approval of the pilot)
* **FLUX is evaluation-only.** In the CPU notebook it is reported in its own `heldout_generator_exploratory` section. It is excluded from:
  * the pooled gate;
  * the per-generator table and the transfer matrix;
  * the VAE-control decisions;
  * any preprocessing choice.
* **Pilot photos are recorded** (`pilot_photo_use` in `run3_pilot_report.json`).
  * The decision-grade gate excludes the pilot's training-generator photos.
  * The final cross-generator evaluation uses FLUX photos not used in the pilot (selection ranks ≥ 60).
* **Pilot-driven decisions** (R3-D7, R3-D8, R3-D17) are logged in `pilot_driven_decisions`, together with the analyses that inform them.
* **SDXL downscaling (R3-D17):** downscaled vs crop-only SDXL images (no resampling), against the same source photos, plus `hf_ratio` medians.
* **Naming:** **TGIF-D5** = TGIF variation selection (training only); **F2-D5 (R3-D5)** = one generator per F2 source photo.
