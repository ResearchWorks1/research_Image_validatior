# Phase 2 run 3 F2 pilot: technical and scientific validation

**Reviewed 2026-11-25 on the laptop, read-only, from the downloaded `data\incoming\run3_validation\` (92 files, 1.3 GB). Nothing there was modified.**
* Review copies: `data\colab_runs\phase2_run3_validation\`:
  * `import_record.json`: sha256 of all 92 files and the archive verification;
  * `work_gpu\` and `work_cpu\`: the two state tars, unpacked;
  * `feature_directions_raw.json`.
* Scripts:
  * `colab\v10_proposed\run3_f2_counts.py`;
  * `run3_flux_v10_check.py` (after mode);
  * scratchpad `verify_run3.py` and `feature_dirs.py`.
* No image was regenerated. No threshold, split, label, prompt or seed was changed. CP2 is **not** approved. Phase 3 has not started.

## 0. Summary
| | Result |
|---|---|
| Data integrity | **PASS**: 24/24 archives verified member by member; all evidence copies intact; approvals bound to the right packages |
| Final F2 counts | **230 eligible F2 images confirmed** (+230 paired source photos): 175 from the training generators, 55 FLUX (held out) |
| **F shortcut gate** (pooled, matched, ≤ 0.65) | **FAIL: AUC 0.8345, 95% CI [0.797, 0.871]**. The whole CI is above 0.65 (pilot, exploratory per R3-D21) |
| Leakage | **PASS** (0 overlaps, 0 duplicates, 0 split crossings) |
| LaMa | L1 reference **35.57 dB PASS** (run 1/2 conventions: 23.06 dB); L2 20-example check **FAIL** (4/20 below 30 dB, min 26.47); LaMa stays excluded |
| E2 (TGIF processing) | **Not identified**, so `f2_pilot_e2` is empty, **as designed** |
| VAE control | 0.48–0.58: the decoder **does not** explain the cue |
| Main cause of the cue | F2 images are **smoother** (less high-frequency energy, less sharp) than their own source photos, in all 4 generators. This is not size, format, JPEG tables or (for 3 of 4 generators) resampling |
| **Recommendation** | **Do not approve CP2 with the current recipe yet.** Decide R3-D8 first, informed by a short CPU-only follow-up analysis of the existing pilot (§11) |

## 1. Integrity of the download
* **Archives:** all **24 archives** verified. For each, the tar sha256 equals its manifest, every member's sha256 matches, nothing is missing and nothing is unexpected.
  * Current: 10 (4 pilot, 4 VAE, sources, `sd1_coco_val_evidence`).
  * `evidence/attempt1`: 7.
  * `evidence/pre_flux_retry`: 7.
* **Evidence:**
  * attempt 1: 16/16 files equal the laptop record (`run3_attempt1_record.json`);
  * pre-FLUX snapshot: 16/16;
  * v9 FLUX records: 5/5.
* **Non-FLUX archives** (14 files) are byte-identical to the pre-FLUX snapshot.
* **Approvals:**
  * `R3-D24` is bound to v9 `85245ddc…`;
  * `R3-D25` is bound to v10 `da29f93c…184212`, the same as the laptop package.
* **Recovery records:**
  * `regenerations.json`: PixArt reset (attempt 1: 11 made / 49 rejected), then the FLUX reset (v9: 0 / 60, R3-D25).
  * `crash_retries.json`: one R3-D24 retry.
* **Stages:**
  * GPU: all 9 stages `ok`; `run_complete` (94 stored members, no problems).
  * CPU: all 10 stages `ok`; `run_complete` (290 members, 11 required files, no problems).
* **Laptop re-run of the after-check:** `[MODE 'after': 16/16 checks OK]`, `FLUX REGENERATION VERIFIED`.
* `work_state_*.prev.tar` differ from the current tars. That is expected: `.prev` is the sync before the last one.

**One defect (mine) in the CPU notebook:**
* It never installs `onnxruntime`; the run-2 notebook did.
* I2 therefore failed twice (`ModuleNotFoundError`) before you installed it by hand. The third attempt succeeded.
* The installed version was not recorded, a small reproducibility gap for the LaMa numbers.
* Fix for the next package: pin it in cell 0.

## 2. Final F2 counts (from the stored manifests)
| Generator | Planned | Rejected at generation | Accepted at generation | Source-relation (NCC ≥ 0.60) | **Eligible** | Split |
|---|---|---|---|---|---|---|
| SDXL base 1.0 | 60 | 0 | 60 | 0 | **60** | training 46 / validation 10 / testing_candidate 4 |
| PixArt-Σ 512 | 60 | 0 | 60 | 1 | **59** | 39 / 9 / 11 |
| SD3.5 Medium | 60 | 3 | 57 | 1 | **56** | 34 / 9 / 13 |
| FLUX.1-schnell (held out) | 60 | 4 | 56 | 1 | **55** | testing_candidate_unseen_generator 55 |
| **Total** | 240 | 7 | **233** | **3** | **230** | training generators: training 119 / validation 28 / testing_candidate 28 |

**The expected 230 is correct.** Further checks:
* `manifests/f2_pilot_manifest.jsonl` has 230 F + 230 A = 460 rows, and every F has its A.
* The CPU `run3_pilot_manifest.jsonl` has the same 460 rows.
* The archives hold every accepted image: 3 files each, so 180 / 180 / 171 / 168.
* VAE control: 2 files each, so 120 / 120 / 114 / 112.
* Sources: 240.

**Rejected IDs (COCO train2017):**
| Stage | Generator | COCO id (split) | Reason |
|---|---|---|---|
| source | SD3.5 | 313735 (training), 26241 (training), 394653 (validation) | source photo effectively greyscale |
| source | FLUX | 304036, 309261, 316667 | source photo effectively greyscale |
| source | FLUX | 313608 | source JPEG is mode L (greyscale file) |
| source_relation | FLUX | 433019 | NCC 0.6682 |
| source_relation | PixArt | 373255 (training) | NCC 0.752 |
| source_relation | SD3.5 | 427467 (training) | NCC 0.6023 |

* "Source" rejects are made *after* generation, so 7 images (2.9%) were generated and then discarded.
* At full scale, pre-screening the sources would save that GPU time. Results would not change: the same photos are excluded.

**CLIP QC** (R3-D23, record-only, alpha 0.01):
* 5 of 233 flagged (2.1%): FLUX 3713 and 536467; PixArt 36911 and 357244; SD3.5 418152.
* All p-values are 0.011–0.029, just above alpha.
* All 5 remain eligible, as the record-only policy requires. 0 were rejected.

## 3. Shortcut gate: pooled training generators (175 pairs, 350 images)
| Policy | AUC | 95% CI |
|---|---|---|
| raw | 0.876 | [0.841, 0.910] |
| loader (training augmentation) | 0.735 | [0.687, 0.784] |
| canonical | 0.827 | [0.789, 0.868] |
| **matched (gate)** | **0.8345** | **[0.797, 0.871]**. Point FAIL; `ci_includes_gate` false |

**Compared with the threshold and with run 2:**
* **Threshold 0.65:** the point estimate is 0.18 above it. Even the lower CI bound (0.797) is far above. At pilot size the FAIL is not borderline.
  * R3-D21 still applies: the pilot is exploratory, and the decision-grade gate is computed on non-pilot photos.
* **Run 2 (OpenSDI class F): 0.863**, also driven by `hf_ratio`. F2 is only 0.03 lower. Run 2 has no CI, so the difference cannot be tested; it is small.
* **What F2 did fix:** width, height, pixel count, aspect and format are all exactly **0.5**. JPEG tables match the source in **100%** of images. JPEG grid strength is only 0.57.
* **What remains** is the same cue as run 2: image smoothness.

**Single features (matched):**

| Feature | AUC |
|---|---|
| **hf_ratio** | **0.817** |
| **sharpness (lap_var)** | **0.762** |
| brightness mean | 0.597 |
| JPEG grid | 0.572 |
| saturation | 0.533 |
| brightness std | 0.522 |
| size and aspect | 0.50 |

## 4. Per generator, feature direction, transfer
| Generator | n | AUC (matched) | 95% CI | Strongest features |
|---|---|---|---|---|
| SDXL | 120 | **0.925** | [0.875, 0.969] | sharpness 0.906, hf_ratio 0.902, saturation 0.818, contrast 0.809 |
| PixArt-Σ | 118 | **0.856** | [0.798, 0.914] | hf_ratio 0.871, sharpness 0.758, saturation 0.691 |
| SD3.5 | 112 | **0.787** | [0.719, 0.855] | brightness 0.737, hf_ratio 0.701, sharpness 0.609 |

All three FAIL, with CIs entirely above 0.65.

**Direction** (raw files, F2 vs its own source; `feature_directions_raw.json`):
| Generator | hf_ratio F / source (F lower in % of pairs) | Sharpness F / source (F lower %) | Colour and tone |
|---|---|---|---|
| SDXL | 0.179 / 0.286 (93%) | 5.87 / 7.66 (92%) | **less saturated** (0.18 vs 0.30, F lower in 87%), **lower contrast** (88%) |
| PixArt-Σ | 0.157 / 0.275 (97%) | 6.17 / 7.39 (86%) | **more saturated** (0.44 vs 0.32) |
| SD3.5 | 0.223 / 0.284 (79%) | 6.81 / 7.43 (57%) | **brighter** (0.61 vs 0.48, F brighter in 80%) |
| FLUX (held out) | 0.238 / 0.286 (78%) | 6.85 / 7.44 (69%) | brighter and more saturated |

**Transfer matrix** (fit on the row's generator, scored on the column's; matched):

| fit ↓ / score → | SDXL | PixArt | SD3.5 |
|---|---|---|---|
| SDXL | 0.925 | 0.734 | 0.676 |
| PixArt | 0.822 | 0.856 | 0.703 |
| SD3.5 | 0.711 | 0.766 | 0.787 |

**Reading:**
* All off-diagonal values are 0.68–0.82, so a **shared** cue exists: smoothness, the same direction in every generator.
* On top of it each generator has its **own** colour or tone shift: SDXL desaturated, PixArt saturated, SD3.5 bright.

**SDXL downscaling (R3-D17):**
* Stored (×0.625 INTER_AREA) 0.925 [0.875, 0.969] vs crop-only, no resampling: 0.898 [0.839, 0.949].
* hf_ratio: downscaled 0.179, crop-only 0.209, source 0.286.
* The downscale adds a small amount (the CIs overlap). SDXL is strongly separable even without it.
* The other three generators are not resampled at all, only centre-cropped (`fgen.to_source_size`).

**Metadata:** `file_bytes` 0.749 and `bytes_per_pixel` 0.760 are **warn** flags.
* With identical JPEG tables, smoother images compress to smaller files, so this is a consequence of the same cue.
* A pixel-based model does not see the file size, but it does see the content that causes it.

## 5. VAE controls: is the decoder the cause?
| Generator | VAE round trip vs original (matched) | 95% CI |
|---|---|---|
| SDXL | 0.574 | [0.518, 0.639] |
| PixArt-Σ | 0.578 | [0.527, 0.638] |
| SD3.5 | 0.477 | [0.408, 0.548] |

* Real photos that are only encoded and decoded by each generator's VAE are **almost indistinguishable** from the originals (0.48–0.58), while F2 separates at 0.79–0.93.
* So the VAE decoder **is not** the main source of the cue. The smoothness arises in **generation itself**: the denoiser produces latents with less fine stochastic detail, such as sensor noise and grain, than camera photos have.
* R3-D8's scenario ("gate fails and the VAE control explains the cue") is therefore **not** what happened.
* The gate fails, and the cue is **not** explained by the decoder.

**Possible sources of the cue, as the evidence stands:**
| Candidate | Evidence | Verdict |
|---|---|---|
| Size, aspect, format, JPEG tables | all 0.5; tables 100% matched | excluded |
| JPEG double compression | grid 0.57; both classes are compressed once with the same tables | minor |
| Resampling | none for PixArt, SD3.5, FLUX; SDXL crop-only still 0.898 | minor (SDXL only) |
| VAE decoder | VAE controls 0.48–0.58 | excluded as the main cause |
| **Generated content is smoother than camera photos** | hf_ratio and sharpness lower in 78–97% of pairs, in all 4 generators | **main cause** |
| Generator colour and tone style | per-generator saturation and brightness shifts | secondary, generator-specific |
| Source photos | COCO photos carry camera noise and Flickr processing; the source-domain probe (COCO-train vs TGIF A) gives 0.688 [0.628, 0.746] | context (no threshold, R3-D11) |

## 6. LaMa (approved threshold 30 dB, unchanged)
| Check | Run-3 conventions (BGR, mask dilate 15, bilinear reference) | Run 1/2 conventions (RGB, no dilation, bicubic) |
|---|---|---|
| L1 model-card reference, full frame | **35.57 dB: PASS** (inside mask 25.23, outside 43.69) | 23.06 dB (inside 12.06) |
| L2: 20 TGIF validation examples, ONNX vs independent TorchScript big-lama | **FAIL**: median 33.78 dB, min 26.47; **4/20 below 30** (26.47, 26.84, 28.12, 29.76) | control: median 24.62, min 16.70 (worse in every summary, as expected) |

**Reading:**
* The corrected conventions are right: +12.5 dB on the reference, and better on the examples.
* The L2 failures are the examples with the largest masks: mask fraction 0.24–0.31 vs 0.02–0.41 overall. The correlation between mask size and PSNR is −0.46.
* Inside the mask the two implementations agree only at 20–37 dB. They are two different exports of the model, and full-frame PSNR falls as the mask grows.
* Outside the mask, both leave the pixels unchanged (20/20).
* The rule ("every example ≥ 30 dB") is not met, so **`lama_validation_passed = false`** and LaMa stays excluded. No LaMa edits exist in the pilot.
* Whether to keep, relax the rule for, or drop LaMa is your decision. The threshold is unchanged.

## 7. Leakage (J)
* 230 F2 photos.
* Overlap with every held-out set is **0**: TGIF in every split, CocoGlide, the SuSy sample, OpenSDI test (entire and unstructured), OpenSDI train entire, and every OpenSDI scanned number.
* 0 groups in more than one split; 0 F2 groups inside TGIF; 0 exact pixel duplicates.
* `ok: true`. **PASS.**

## 8. SD1 evidence, E2 and `f2_pilot_e2`
* **What SD1 did:** 40 TGIF originals were compared with the same COCO val2017 photos under every candidate transform. 13 were square originals (612 squash) and 27 long-side originals (960). The 39 COCO files are archived in `sd1_coco_val_evidence` (verified).
* **Rule:** a transform is identified only if it wins at least 60% of pairs and leads by at least 1.0 dB.
* **Result:**
  * Square: every resampling filter ties at 43.4 dB; win share 8%, margin 0.0.
  * Long side: `long_side960_cv2_lanczos4` 33.2 dB, ahead of `pil_bicubic` by only 0.01 dB; win share 4%.
* The *size* is clear (612 square, 960 long side), but the *filter* cannot be told apart. So **E2 is not identified**.
* **Why `f2_pilot_e2` is empty, and why that is expected:** E2 images are made only when SD1 identifies a transform. The folder was never created, `backup_dataset` reported "skipped: empty", and K records `gate_pooled_E2: "E2 not identified (SD1): not run"`.
* R3-D7 (E1 vs E2) is therefore decided on E1 evidence only, unless you want E2 defined by size alone. That would be a new decision.

## 9. Fallback edits (FB2)
* 29 run-2 D2 fallback edits screened: **7 training candidates**, 22 not.
* The 22 fail the rules "training split" and "photo not in validation or test" (all 22), and one also fails the changed-in-mask minimum.
* This is identical to the laptop result on run 2's data. They are training candidates only, never evaluation.

## 10. FLUX (held out, exploratory only; never used for any decision)
| Measure | Value |
|---|---|
| FLUX vs its own source (matched) | **0.697** [0.595, 0.793], n = 110 |
| Probe fitted on the 3 training generators, scored on FLUX | **0.693** |
| Direction | smoother (hf_ratio 0.238 vs 0.286, lower in 78% of pairs), brighter and more saturated |
| Generation | 56/60 accepted, 0 non-finite / near-uniform, 5.4 s per image, 4 steps, NF4 transformer, fp16, VAE fp32 (R3-D25) |
| CLIP QC flags | 2 of 56 (p 0.020, 0.021) |

**Reading:**
* FLUX separates less than the training generators, but the training-generator cue partly **transfers** (0.69) to an unseen generator. That is consistent with smoothness being a generic trait of generated images.
* Confounders: NF4, fp16 and only 4 steps.
* These 60 pilot photos are excluded from the final cross-generator evaluation (selection ranks ≥ 60).

## 11. Scientific gates
| Gate or check | Status |
|---|---|
| Integrity (archives, evidence, counts, approvals, completion) | **PASS** |
| Leakage | **PASS** |
| Labels, splits, frozen test split, thresholds unchanged | **PASS** (no change anywhere) |
| **F shortcut gate, pooled (≤ 0.65)** | **FAIL**: 0.8345 [0.797, 0.871]; exploratory (R3-D21), but far from the threshold |
| Per-generator gate | **FAIL** ×3 |
| LaMa L1 reference ≥ 30 dB | **PASS**: 35.57 |
| LaMa L2 all 20 examples ≥ 30 dB | **FAIL**: 4/20 |
| E2 identification | **inconclusive**: not identified |
| Source domain | **BLOCKED**: no threshold (R3-D11); 0.688 |
| Metadata flags | **WARN**: file_bytes 0.749, bytes_per_pixel 0.760 |
| VAE control as the explanation (R3-D8) | **not supported**: VAE controls 0.48–0.58 |
| CLIP QC | record-only: 5/233 flagged, all close to alpha |
| Fallback candidates | 7 (as expected) |

## 12. Open decisions and recommendation
**Open decisions:**
* **R3-D8** (now the key decision): the gate fails, and the cue is *not* the decoder.
* **R3-D7:** E1 vs E2. E2 is not identified.
* **R3-D11:** source-domain threshold.
* **R3-D17:** SDXL downscale. The evidence says a small extra cue.
* **R3-D23:** CLIP QC alpha and enforcement.
* **LaMa:** the L2 rule fails.
* The `testing_candidate` rows of the training generators.

**The scientific problem in one sentence:** with size, format and JPEG encoding matched exactly, generated images remain **systematically smoother** than real camera photos. A 10-statistic probe separates them at 0.83, and no change in data processing has removed it in two runs (0.863 → 0.835).

**Options for R3-D8 (your choice; I recommend 1 before any CP2):**
1. **CPU-only cue analysis on the existing pilot.** No generation, no threshold change, about 1 h on the laptop or a Colab CPU. It measures how far the cue goes under **class-independent** treatments applied to both classes:
   * light Gaussian or sensor-like noise;
   * blur;
   * 2× downscale;
   * stronger loader augmentation;
   * a frequency-band breakdown.

   It also measures how much the gate is driven by the per-generator colour shifts versus smoothness. This tells you whether a training recipe can neutralise the cue, or whether it is intrinsic.
2. **Keep the recipe and run full generation:** the decision-grade gate would very likely fail as well. The pilot CI lower bound is 0.797. I do not recommend spending about 20 T4 hours on that.
3. **Change the dataset design, for example:**
   * "hard" real photos (downscaled or denoised) and AI images with added grain, so smoothness stops predicting the label;
   * different source photos.

   These need your approval and their own pilot.
4. **Redefine the gate** to treat smoothness as a legitimate AI trait. This is a change to an approved criterion. Only you can make it, and it carries the risk of a detector that learns "smooth = AI", which fails on denoised photos and on AI images with added grain.

**Also before CP2:**
* add the `onnxruntime` pin to the CPU notebook;
* pre-screen greyscale and mode-L sources so GPU time isn't wasted (same exclusions, applied earlier).

## 13. CP2: approval requirements and storage estimates for full F2 generation
**CP2 should not be approved until:**
* R3-D8 is decided (§12);
* the recipe for the full run is fixed (unchanged, or changed with its own pilot);
* R3-D17 is decided (keep SDXL ×0.625 or not), and R3-D7 is settled;
* the CLIP QC mode is fixed (flag or enforce);
* the VAE-control scope is chosen (all photos or a subset);
* the `native.png` retention is chosen (it doubles SDXL storage);
* the Drive free space is confirmed.

**Size of the full selection (frozen, `f2_selection.json`):**
| Generator | Full selection | Already in pilot | Still to generate |
|---|---|---|---|
| SDXL | 1,372 (980 / 181 / 211) | 60 | 1,312 |
| PixArt-Σ | 1,401 (980 / 209 / 212) | 60 | 1,341 |
| SD3.5 | 1,427 (974 / 237 / 216) | 60 | 1,367 |
| FLUX | 600 | 60 | 540 |
| **Total** | 4,800 | 240 | **4,560** |

Splits are given as training / validation / testing_candidate.

**Expected yield:** about 4.2% losses (2.9% source rejects + 1.3% NCC), so about 4,370 eligible. The decision-grade gate (training split, without the pilot groups) would use about 2,690 pairs. About 3,850 training-generator pairs would be eligible across all splits.

**Storage, measured per image in the pilot archives:**
| Item | Per image | Full run (4,560) |
|---|---|---|
| F2 images (native + master PNG + E1 JPEG) | SDXL 1.59 MB (native 1.12); PixArt 0.82; SD3.5 1.03; FLUX 0.94 | **≈ 5.1 GB** |
| VAE control (PNG + E1) | ≈ 0.64 MB | **≈ 2.9 GB** (≈ 0.5 GB for a 200-per-generator subset) |
| Source photos | 0.162 MB | **≈ 0.74 GB** |
| **Total new Drive storage** | | **≈ 8.8 GB**. Without native PNGs ≈ 6.0 GB; with a VAE subset as well ≈ 3.6 GB |

* The existing `run3_validation` is 1.3 GB.
* Free Drive is 15 GB, shared with Gmail and Photos. Archives that are replaced go to the Drive bin and still count until it is emptied.
* VM disk: embeddings are about 2.4 GB at full scale (VM only), plus one model cache at a time, the largest being FLUX at 33.7 GB.

**GPU time (median seconds per image measured on the T4 × count):**
| Generator | Images per hour | Generation hours |
|---|---|---|
| SDXL | 24.7 s per image → 146 per hour | **9.0 h** |
| SD3.5 | 17.7 s → 204 per hour | **6.7 h** |
| PixArt-Σ | 4.3 s → 829 per hour | **1.6 h** |
| FLUX | 5.4 s → 667 per hour | **0.8 h** |
| **Total** | | **≈ 18 h of generation**, about 22–26 T4 hours with encoding, VAE control, checks and per-session model downloads (SDXL 6.9 GB, SD3.5 16.3 GB, PixArt about 2.4 GB plus T5, FLUX 33.7 GB) |

* On free Colab that is many sessions. GPU availability and session length are not guaranteed. The pipeline resumes per unit, so interruptions cost minutes, not data.
* Cutting SDXL's 30 steps or changing any other recipe parameter would be a new decision and would need a pilot.
