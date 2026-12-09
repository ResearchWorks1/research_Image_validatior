# R3-D9: aligned-pair pilot: design v2 (approved design + corrections; FROZEN, implemented)

**v2: 2026-11-25.** Design v1 (`PHASE2_R3D9_ALIGNED_PAIR_DESIGN_v1.md`) was approved by you with corrections. This version includes all of them.
* The authoritative specification is the frozen `experiments/r3d9/aawf_r3d9/resources/config.json`, **sha256 `26953091486619de8440e72939d70313b8b2d266fd05ee9ac3a19a52c299f1d1`**.
* Code: `experiments/r3d9/`. Data facts: `reports/PHASE2_R3D9_DATASET_AVAILABILITY.md`.

**Status: EXPLORATORY PILOT.**
* No verdict approves CP2 or Phase 3, replaces F2, or changes the 0.65 F2 gate, the splits or the evidence.
* R3-D8 stays a completed negative result, with errata E1 and E2.

## 1. Question
Does training on **authentic photos and their aligned VAE reconstructions** (or a hybrid with F2) reduce shortcut dependence, while still identifying **fully AI-generated** images from known generators (validation) and an unseen one (FLUX, exploratory)?

## 2. Safeguards (in the config and every report)
* A low shortcut-probe AUC does not prove the data are unbiased.
* **V (VAE reconstruction) is a distinct PROXY class**, never fully AI-generated ground truth.
* The aligned-pair probe result **does not replace** the F2 gate.
* High CLIP or DINOv2 AUC does not prove robust generalisation.
* A PARTIAL verdict that fails C3 is **not** evidence that aligned training can replace F2 training.
* R3-D9 evaluates **global AI detection only**. It does not establish localisation, complete reference-aware detection or ownership.

## 3. Labels and image types (per photo; one photo = one group)
| Type | Label | Definition |
|---|---|---|
| A | authentic | original COCO JPEG |
| A1 | authentic (control) | A re-encoded once with E1 (A's own JPEG tables) |
| V | ai_reconstructed, **proxy** | decoded A → VAE (fp32, latent mode) → E1 JPEG (stored) |
| Vp | ai_reconstructed, **proxy** | the same reconstruction, stored lossless PNG |
| F | fully_ai | F2 text-to-image, E1 JPEG |
| P-sp / P-fr | ai_spliced / ai_regenerated | TGIF **SD2** training split: exploratory only, never in a criterion |

* Every image of a photo shares the split, the CV fold and the view draws.
* Features are computed from decoded pixel arrays. The file container never reaches a feature, and every image passes the same view (including one JPEG step), so **no class-dependent format signal** can arise from PNG vs JPEG storage.

## 4. JPEG-history controls (correction)
| Condition | Negative vs positive | JPEG steps before the view |
|---|---|---|
| H0 (as stored) | A vs V | 1 vs 2 |
| **H1 (PRIMARY, matched)** | **A1 vs V** | **2 vs 2, same tables** |
| H2 (matched, lossless) | A vs Vp | 1 vs 1 |

* TV is trained on **H1**. C6 requires its out-of-fold AUC under H0 and H2 to stay within 0.10 of H1.
* A diagnostic model TV_H0 (trained on H0) is evaluated on H1 and H2. If it collapses, H0 training exploits JPEG history.
* The real data confirm the controls differ as intended (laptop smoke run): mean |A1 − A| = 0.09 grey levels (one extra E1 step with the same tables); mean |V − Vp| = 1.28 (the E1 step on the VAE output).

## 5. Decoders (correction: verified at tensor level)
* **SDXL vs PixArt VAEs: different weights.** 0 of 248 tensors equal; max |diff| 55.4; median relative L2 difference 0.17. Same architecture and names; the config differs only in `force_upcast` and `sample_size` (`resources/vae_equivalence.json`).
* **Decoder families:** {SDXL}, {PixArt}, {SD3.5}; FLUX separate and exploratory.
* **Architecture families:** 4-channel {SDXL, PixArt} and 16-channel {SD3.5}.
* SD3.5 vs FLUX was not tensor-compared (gated; no token on the laptop). Their file hashes differ.
* **Leave-one-decoder-out (S):** hold out each of the three decoders, and each architecture family.
* With only **two architecture families** among the training decoders, R3-D9 **cannot claim broad decoder independence**. C5 tests only the decoders we have.

## 6. Partitions
| Set | Photos | Use |
|---|---|---|
| **S** (training split) | 119 (SDXL 46 / PixArt 39 / SD3.5 34) | everything that is fitted, selected or calibrated |
| **C** (validation) | 28 (10 / 9 / 9) | **once**, after the write-once freeze |
| T (testing_candidate) | 28 | untouched |
| X (FLUX) | 55 | exploratory, after the freeze |
| E (TGIF SD2) | ≤ 40 sd2-sp + ≤ 40 sd2-fr photos (training split, not frozen) | exploratory, separate stage; a failure there does not affect the primary results |

* Code guards refuse wrong splits and generators.
* SDXL-fr and PS-sp are never selected.
* The laptop dry run uses **pseudo**-validation built from training photos, so real validation and FLUX images were not touched before Colab.

## 7. Views, features, training contrasts
**Views:** Vg = `probe.matched` (512 tile); Vn = native 224×224 crop, no resampling. Both end with a JPEG q U[70, 95] step. The draws depend only on (photo, seed); seeds 0, 1, 2.

**Features:**
* **CLIP** ViT-B/32 @ `3d74acf9…`.
* **DINOv2-small** @ `ed25f3a3…`: CLS concatenated with the mean patch token. Vn is fed without resize or crop.
* **probe-10** and **probe-R**: shortcut probes only.

**Contrasts (fair comparison, correction):**
| Contrast | Training data | Size |
|---|---|---|
| **TF** (F2 baseline) | A vs F | 119 + 119 |
| **TV** (aligned) | A1 vs V | 119 + 119 |
| **TFV** (hybrid, full data) | A, A1 vs F, V | 238 + 238 |
| **TFVm** (hybrid, sample-count matched) | per photo, either (A1, V) or (A, F), by a label-free sha256 parity of the photo id | 119 + 119 |

* All use `class_weight='balanced'`.
* TV_H0 is diagnostic only.
* Every contrast is evaluated on **exactly the same images, views and thresholds rule**.

## 8. Model selection, calibration, freeze (corrections)
* **Classifier:** Pipeline(StandardScaler, LogisticRegression, L2, balanced, max_iter 5000). The scaler is fitted **inside every fit**, so only on training folds.
* **Grouped nested CV on S:**
  * outer GroupKFold(5) over photos;
  * inner GroupKFold(4) on each outer-training part selects (view, C ∈ {0.01, 0.1, 1, 10}) by inner out-of-fold AUC on the contrast's own task (ties: smaller C, then Vg);
  * the outer model scores the held-out photos.
* **Final model:** (view, C) by GroupKFold(5) on all of S, refit on all of S. One model per (contrast, backbone, seed).
* **Primary TV backbone:** the higher mean nested out-of-fold A1-vs-V AUC on S.
* **Threshold τ:** the 95th percentile of the **nested out-of-fold** S scores of original authentic images A (never in-sample). It is the predefined 5% FPR point.
* **Freeze:** τ, (view, C), model coefficient hashes and the primary backbone are written **write-once** to `freeze.json` before any validation, FLUX or TGIF image is loaded.
  * Validation and FLUX code refuse to run without a matching freeze.
  * A changed model file is detected.
  * **No retuning afterwards.**
* **Caveat:** 28 validation photos cannot establish a population FPR of 5% (resolution 1/28 = 3.6%). Observed FPR is reported with its Wilson interval.

## 9. Evaluation
| Code | What | Where |
|---|---|---|
| E-AV | A vs V under H1 (primary), H0, H2 | S out-of-fold, C |
| E-AF | A vs F (primary); A1 vs F | S out-of-fold, C, per generator |
| LODO | as §5, with the frozen (view, C); TV and TF | S |
| JPEG-H | §4 | S out-of-fold |
| ST-A | authentic + blur 0.8 / resolution loss ×0.5 → FPR at τ | C |
| ST-F | F + noise σ 2 → TPR at τ | C |
| ROB | class-independent blur 0.8, JPEG q60, resolution loss ×0.75 → AUC | C |
| FEAT | Spearman ρ(score, hf_ratio / sharpness / saturation / brightness) within class | S out-of-fold |
| X | FLUX: E-AF, E-AV | exploratory |
| E | TGIF SD2 edited vs its original, by mask-area bin | exploratory |

**Reserved conditions are never used:** blur ≥ 1.0, WebP, social chains.

**Metrics:**
* ROC-AUC, PR-AUC, balanced accuracy at τ, TPR and FPR at τ;
* **exact confusion counts (TP / FN / FP / TN)**;
* **Wilson 95% intervals** for TPR and FPR, and photo-bootstrap intervals for everything.

## 10. Statistics (corrections)
* **Bootstrap:** B = 2000 resamples of **photos** (all images of a photo together), seed 0; 95% percentile CIs. The same resamples are used for every model, so comparisons are paired.
* **Paired comparisons against the F2 baseline (TF):** ΔAUC (TV, TFV, TFVm − TF), same backbone, seed and photos, with a CI. Absolute performance is always reported alongside.
* **Pre-registered hypotheses** (primary TV backbone, validation):
  * **H2:** E-AV (H1) AUC > 0.5. p = (1 + #{AUC_b ≤ 0.5}) / (B + 1).
  * **H3:** E-AF AUC > 0.5. Same formula.
  * **H4:** TV's ST-A (blur 0.8) FPR increase < TF's. p = (1 + #{d_b ≥ 0}) / (B + 1), with d = increase_TV − increase_TF.
  * For seeds, p = max over the 3 seeds (intersection-union). Holm-Bonferroni over {H2, H3, H4}, α 0.05.

## 11. Acceptance criteria (provisional exploratory pilot criteria; every seed)
| # | Rule |
|---|---|
| C1 | S, Vg, H1: probe-10 and probe-R out-of-fold AUC ≤ 0.65 (reference only) |
| C2 | primary TV, C, E-AV (H1): AUC ≥ 0.75 and CI lower > 0.55 |
| C3 | primary TV, C, E-AF: AUC ≥ 0.75, CI lower > 0.60, TPR at τ ≥ 0.40, **observed FPR at τ ≤ 0.10** |
| C4 | primary TV, C: ST-A blur FPR increase ≤ 0.10 **and** ≤ TF's (same backbone) |
| C5 | LODO: E-AV (H1) AUC ≥ 0.70 for each held-out decoder (SDXL, PixArt, SD3.5) |
| C6 | S: TV out-of-fold AUC under H0 and H2 ≥ the H1 AUC − 0.10 |

**Verdicts:**
| Verdict | Condition |
|---|---|
| SUPPORTED (pilot level) | C1–C6 all pass |
| PARTIAL | C1 and C2 pass, one or more of C3–C6 fail; **every failed criterion is named** |
| NOT SUPPORTED | C1 or C2 fails |

A PARTIAL failing C3 carries the note "not evidence that aligned training can replace F2 training". No verdict approves CP2.

## 12. AAWF integration
* **Three separate concepts:**
  * **AI involvement** (this pilot);
  * **reference-image derivation** (is the query derived from a registered reference?);
  * **ownership** (pHash and watermark verification).
* V is a distinct proxy class.
* All original images and ownership-verification signals are unchanged.
* **R3-D9 evaluates global AI detection.** It does not establish local-edit localisation or complete reference-aware detection. The TGIF SD2 module only shows how a global score behaves on partial edits (by mask area).

## 13. Previous protocol deviations (R3-D8, permanently documented)
* **E1:** TGIF `ps-sp` is Adobe Firefly generative fill, **AI-generated editing**. R3-D8 wrongly called it non-AI.
* **E2:** R3-D8 exposed **40 SDXL-fr and 40 PS-sp training-split photos**. The exact list is in `reports/R3D8_EXPOSED_RESERVED_SAMPLES.json`, with sample ids, groups and sha256s. They must not be described as untouched future tests.
  * Unexposed training-split photos of those variants: 7 SDXL-fr and 10 PS-sp.
* Historical R3-D8 results are not modified; only errata were added.

## 14. Proposed unexposed data for future decision-grade tests (not used now; your decision)
* TGIF **testing** and **validation** splits of SDXL-fr and PS-sp, excluding the frozen test split's photo groups. Never read by any run.
* TGIF2 (FLUX inpainting variants), never downloaded.
* Non-pilot F2 photos (selection ranks ≥ 60 per generator) and non-pilot FLUX photos (ranks ≥ 60), after any CP2.

## 15. Resources
* **Colab CPU:** about 1.5–3 h. Estimate from the laptop smoke timings in the delivery note; resumable.
* **Drive:** about 100–200 MB, only in `phase2_store/r3d9_aligned/`.
* **VM:** about 2 GB (inputs 0.75 GB, images, CLIP 0.6 GB, DINOv2-s 0.1 GB, TGIF subset).
* **GPU:** none.

## 16. Literature
See v1 §13. All nine papers were verified online on 2026-11-25, with exact titles, venues and links.
