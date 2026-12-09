# R3-D9 CPU aligned-pair pilot: scientific validation report

**Reviewed 2026-11-26.**
* Source: `data/incoming/r3d9_aligned/` (96 files, 46 MB). Review record: `data/colab_runs/r3d9_aligned_review/`.
* Status: EXPLORATORY PILOT, COMPLETED.
* **Verdict: NOT SUPPORTED** (pre-registered rules; failed C2, C3, C4, C5).
* CP2: NOT APPROVED. Phase 3: NOT APPROVED. The F2 gate (0.65), the frozen splits and the thresholds are unchanged.
* No new experiment was started for this review.

Terms:
* **A** = authentic photo.
* **A1** = A re-encoded with the same E1 JPEG settings.
* **V** = VAE reconstruction of A (E1 JPEG); **Vp** = the same reconstruction stored as lossless PNG.
* **F** = fully generated F2 counterpart.
* **TF** = trained A vs F ("F2-only").
* **TV** = trained A1 vs V ("aligned pair").
* **TFV** = A, A1 vs F, V ("full hybrid").
* **TFVm** = hybrid with the same number of training samples as TF ("count-matched hybrid").
* **TV_H0** = diagnostic: A vs V without the matched JPEG history.
* **E-AF** = test A vs F; **E-AV(H1)** = test A1 vs V.
* Validation set = 28 photos (SDXL 10, PixArt 9, SD3.5 9), 3 seeds, frozen models.
* τ = the frozen threshold: 5% out-of-fold FPR on the 119 training photos.

## 0. Summary
1. **Integrity: complete and verified.**
   * All files present; the config is byte-identical to the package.
   * The freeze lock, S_results hash and 30 model hashes verify.
   * Every validation score was re-predicted from the frozen models (max difference 1e-16).
   * The verdict was recomputed independently and matches.
   * Earlier evidence is unchanged (Run 3 92/92, R3-D8 180/180, Run 2 13/13).
2. **The VAE trace is barely visible to frozen features.** A1-vs-V AUC:
   * training out-of-fold: 0.57–0.62;
   * validation: CLIP 0.61–0.70, DINOv2 0.57–0.59.
   * At τ the aligned model detects almost no reconstructions (TPR 0–4%).

   C2 (≥ 0.75) fails on every seed. The laptop early warning (about 0.55) is confirmed.
3. **Despite that, the aligned model transfers to fully generated images.** TV-CLIP gives E-AF AUC 0.82–0.90 (H3 rejected; Holm p = 0.0015), with **0 false positives in 84 validation decisions**.

   But at the frozen threshold it finds only 11–54% of F2 images. C3 passes on seed 0 only.
4. **Aligned training sharply reduces the blur shortcut** (H4 rejected; Holm p = 0.0015):

   | Model | Blur σ 0.8 on authentic photos: FPR increase |
   |---|---|
   | F2-only CLIP | +54 to +64 points |
   | Aligned CLIP | +4 to +14 points |

   C4 still fails on 2 seeds because its absolute limit is 10 points: 4 of 28 photos = 14.3 points.
5. **Decoder independence fails (C5).** Leave-one-decoder-out A1-vs-V AUC is 0.58–0.67 (< 0.70 required).

   Trained on the 16-channel SD3.5 decoder alone, transfer to 4-channel generators' F2 drops to 0.63–0.65.
6. **JPEG history is not a confound (C6 passes).** Matched double JPEG, stored JPEG and lossless PNG give the same AUC within 0.01.
7. **The hybrids are no better than F2-only on F2 detection.** ΔAUC −0.05 to +0.02; most CIs include 0.

   They inherit most of its blur sensitivity (+44 to +48 points vs +58).
8. **DINOv2 is the robust but weaker branch.**
   * F2-only DINOv2: E-AF 0.85, nearly unchanged by blur, JPEG 60 and downscaling; blur FPR increase +4 points.
   * CLIP: higher clean AUC (0.945), but strongly blur-dependent.
9. **Exploratory:**
   * **FLUX** (unseen generator): F2-only CLIP 0.92, aligned CLIP 0.79. The FLUX VAE trace is not detected (≈ 0.50–0.60).
   * **TGIF SD2:**
     * full-regeneration inpainting: up to 0.78;
     * **spliced inpainting: 0.50–0.53 for every model.** Global detectors cannot see local edits.
10. **Item 13 conclusion:** a trainable low-level forensic representation is scientifically justified as the next direction for the VAE trace, under conditions (§9). The most direct published evidence is Rajan et al. (ICLR 2025): they fine-tuned a ResNet-50 end-to-end on aligned pairs, while frozen-CLIP linear-probe baselines generalised poorly.

## 1. Verification (items 1–2)
| Check | Result |
|---|---|
| Completeness | 96 files: config, stage0, 24 feature files (S, C, X, E × 2 views × 3 seeds), 30 models + 30 OOF files, S/C/X/E results, freeze, verdict, report. No E_failed.json, so TGIF ran |
| Package used | `aawf_r3d9_package.zip`, sha256 `28c2a219…6cd02`, version `phase2_r3d9_cpu_v1` (recorded by the run), laptop_dryrun False |
| Config | `config.json` is byte-identical to the package's config; sha256 `26953091…f1d1` |
| Inputs | 19 Run 3 files and the Run 2 work_state, hash-checked by the notebook against the laptop record (listed in `r3d9_report.json`) |
| Freeze | `freeze.json` sha256 `042d144c…a714` equals freeze.sha256; locked 2026-11-25 18:58:45 UTC; S_results hash and all 30 model hashes verify (`require_freeze`) |
| Thresholds | each τ equals the 95th percentile of its stored out-of-fold authentic scores (30/30); S out-of-fold FPR 0.0504 by construction |
| Recomputation | validation scores re-predicted from the frozen models and features: max abs difference 1.1e-16. ROC-AUC, PR-AUC and all confusion counts match. C1–C6 and the verdict recomputed independently: NOT SUPPORTED, failed C2, C3, C4, C5 |
| Stage 0 | 0.8345 [0.7969, 0.8712] and VAE controls 0.5736 / 0.5777 / 0.477: exact |
| Photos | S 119 (SDXL 46, PixArt 39, SD3.5 34); C 28 (10 / 9 / 9); X 55 FLUX; E 80 TGIF (40 sd2-fr, 40 sd2-sp). Test candidates never loaded (guarded) |
| Environment | Colab CPU: Python 3.13.18, torch 2.14.1+cpu, transformers 5.22.1, scikit-learn 1.6.1 |
| Earlier evidence | Run 3 92/92, R3-D8 180/180, Run 2 13/13 files unchanged; v10 and R3-D8 packages unchanged |

**Ordering limitation.** That validation, FLUX and TGIF ran only after the lock is enforced by code: every evaluation calls `require_freeze`, and nothing can be refit after it. The downloaded file timestamps cannot independently prove the order.

## 2. Training comparison (items 3–4, 6–7)

### 2.1 Validation, mean over 3 seeds (28 photos; per-seed values in §2.3 and `results_table.txt`)
| Training | Backbone | E-AF ROC-AUC | PR-AUC | Bal. acc. | TPR at τ | FPR at τ | E-AV(H1) AUC | TPR on V at τ |
|---|---|---|---|---|---|---|---|---|
| F2-only (TF) | CLIP | **0.945** | 0.953 | **0.875** | 0.905 | **0.155** | 0.572 | 0.214 |
| F2-only (TF) | DINOv2 | 0.852 | 0.831 | 0.720 | 0.571 | 0.131 | 0.515 | 0.167 |
| Aligned (TV) | CLIP | 0.854 | 0.885 | 0.631 | 0.262 | **0.000** | **0.644** | 0.012 |
| Aligned (TV) | DINOv2 | 0.743 | 0.728 | 0.524 | 0.060 | 0.012 | 0.585 | 0.012 |
| Full hybrid (TFV) | CLIP | 0.941 | 0.950 | 0.869 | 0.821 | 0.083 | 0.616 | 0.119 |
| Full hybrid (TFV) | DINOv2 | 0.847 | 0.840 | 0.732 | 0.583 | 0.119 | 0.542 | 0.191 |
| Count-matched hybrid (TFVm) | CLIP | 0.932 | 0.941 | 0.851 | 0.786 | 0.083 | 0.616 | 0.107 |
| Count-matched hybrid (TFVm) | DINOv2 | 0.852 | 0.863 | 0.714 | 0.488 | 0.060 | 0.526 | 0.107 |
| TV_H0 (diagnostic) | CLIP | 0.852 | 0.883 | 0.601 | 0.202 | 0.000 | 0.640 | 0.012 |
| TV_H0 (diagnostic) | DINOv2 | 0.743 | 0.728 | 0.560 | 0.143 | 0.024 | 0.583 | 0.048 |

**Training set, nested out-of-fold (119 photos):**

| Model | Own-task AUC | E-AF | E-AV(H1) |
|---|---|---|---|
| TF-CLIP | 0.978–0.990 | (own task) | 0.57–0.60 |
| TV-CLIP | 0.603–0.612 | 0.79–0.84 | (own task) |
| TFV-CLIP | 0.79 | 0.96–0.97 | 0.61–0.62 |
| TV-DINOv2 | 0.57–0.61 | 0.61–0.68 | (own task) |

CLIP chose the native 224 crop (Vn) for every contrast; DINOv2 chose the matched 512 tile (Vg). This points to fine pixel detail mattering for CLIP's decisions.

### 2.2 Paired differences against F2-only (same backbone, seed and photos; photo bootstrap)
| Training | E-AF ΔAUC (seeds 0 / 1 / 2) | E-AV(H1) ΔAUC |
|---|---|---|
| TV-CLIP | −0.045, **−0.093**, **−0.135** (CIs exclude 0 for seeds 1 and 2) | **+0.094**, +0.050, **+0.070** |
| TFV-CLIP | +0.018, −0.017, −0.014 (all CIs include 0) | **+0.065**, +0.029, +0.036 |
| TFVm-CLIP | +0.022, **−0.049**, −0.014 | **+0.086**, +0.010, +0.036 |
| TV-DINOv2 | −0.066, −0.144, −0.116 (CIs include 0) | **+0.075**, **+0.079**, **+0.055** |
| TFV-DINOv2 | +0.008, −0.001, −0.019 | +0.027, **+0.027**, **+0.026** |
| TFVm-DINOv2 | +0.003, +0.010, −0.010 | +0.012, 0.000, +0.020 |

Bold = 95% CI excludes 0.

**Interpretation:**
* Adding aligned pairs costs almost nothing on F2 detection and gains a small, significant amount on the VAE trace.
* Aligned-only training loses 5–14 AUC points on F2 detection.
* The count-matched hybrid behaves like the full hybrid. The hybrids' behaviour is therefore not explained by extra training data.

### 2.3 Exact confusion matrices at the frozen τ (validation; E-AF = A vs F, 28 + 28)
| Model | Seed | TP / FN / FP / TN | TPR [Wilson 95%] | FPR [Wilson 95%] | ROC-AUC [boot 95%] | PR-AUC [95%] | Bal. acc. [95%] |
|---|---|---|---|---|---|---|---|
| TV-CLIP | 0 | 15 / 13 / 0 / 28 | 0.536 [0.358, 0.705] | 0.000 [0.000, 0.121] | 0.897 [0.819, 0.964] | 0.917 [0.855, 0.969] | 0.768 [0.679, 0.857] |
| TV-CLIP | 1 | 4 / 24 / 0 / 28 | 0.143 [0.057, 0.315] | 0.000 [0.000, 0.121] | 0.847 [0.732, 0.932] | 0.879 [0.794, 0.948] | 0.571 [0.518, 0.643] |
| TV-CLIP | 2 | 3 / 25 / 0 / 28 | 0.107 [0.037, 0.272] | 0.000 [0.000, 0.121] | 0.819 [0.691, 0.917] | 0.859 [0.776, 0.936] | 0.554 [0.500, 0.625] |
| TF-CLIP | 0 | 24 / 4 / 5 / 23 | 0.857 [0.685, 0.943] | 0.179 [0.079, 0.356] | 0.941 [0.865, 0.987] | 0.955 [0.903, 0.990] | 0.839 [0.732, 0.929] |
| TF-CLIP | 1 | 27 / 1 / 6 / 22 | 0.964 [0.823, 0.994] | 0.214 [0.102, 0.395] | 0.940 [0.869, 0.987] | 0.940 [0.868, 0.989] | 0.875 [0.786, 0.946] |
| TF-CLIP | 2 | 25 / 3 / 2 / 26 | 0.893 [0.728, 0.963] | 0.071 [0.020, 0.227] | 0.954 [0.866, 0.999] | 0.964 [0.903, 0.999] | 0.911 [0.804, 0.982] |

**Aligned pair (E-AV(H1) = A1 vs V), TV-CLIP:**

| Seed | TP / FN / FP / TN | ROC-AUC [95%] |
|---|---|---|
| 0 | 1 / 27 / 0 / 28 | 0.696 [0.622, 0.792] |
| 1 | 0 / 28 / 0 / 28 | 0.615 [0.545, 0.703] |
| 2 | 0 / 28 / 0 / 28 | 0.620 [0.542, 0.711] |

All 30 model × seed confusion matrices are in `R3D9_REPORT.md` and `C_results.json`. Other validation tasks have their own TP/FN/FP/TN and CIs there: H0, H2, A1-vs-F, FLUX.

**Threshold transfer:**
* F2-only CLIP's τ was calibrated at 5% FPR on the training photos, yet reached **15.5%** on validation (5, 6 and 2 of 28). Its false-positive rate is not stable across photo sets.
* The aligned model stayed at 0/28 on all seeds.
* With 28 photos, FPR resolution is 3.6 points and the upper Wilson bound at 0/28 is 12.1%.

### 2.4 CLIP vs DINOv2 (item 4)
* **CLIP** is better on every clean task (E-AF 0.945 vs 0.852; A1-vs-V 0.64 vs 0.59) and was selected as the primary aligned backbone by the pre-registered rule.
* **DINOv2** is less smoothness-dependent:

| | F2-only blur FPR increase | ROB E-AF under blur / JPEG 60 / downscale 0.75 |
|---|---|---|
| CLIP | +58 points | 0.85 / 0.92 / 0.88 |
| DINOv2 | +4 points | 0.84 / 0.84 / 0.84 |

  The DINOv2 F2-only score correlates weakly with authentic-image sharpness (Spearman ρ −0.06); CLIP's correlates at −0.32.
* **Both backbones fail on the VAE trace.** Neither is suitable alone.

## 3. Acceptance criteria (item 5; primary aligned backbone CLIP, every seed required)
| Criterion | Rule | Seed 0 | Seed 1 | Seed 2 | Result |
|---|---|---|---|---|---|
| C1 shortcut probes on aligned pairs (H1) | probe-10 and probe-R ≤ 0.65 | 0.573 / 0.604 | 0.570 / 0.589 | 0.569 / 0.613 | **PASS** |
| C2 aligned trace detectable | E-AV(H1) AUC ≥ 0.75 and CI low > 0.55 | 0.696 [0.622] | 0.615 [0.545] | 0.620 [0.542] | **FAIL** |
| C3 transfer to F2 | AUC ≥ 0.75, CI low > 0.60, TPR ≥ 0.40, FPR ≤ 0.10 | 0.897, 0.819, 0.536, 0.000 ✓ | 0.847, 0.732, **0.143**, 0.000 | 0.819, 0.691, **0.107**, 0.000 | **FAIL** (TPR) |
| C4 blur robustness | FPR increase ≤ 0.10 and ≤ TF's | **0.143** (TF 0.643) | 0.036 (TF 0.571) ✓ | **0.143** (TF 0.536) | **FAIL** (absolute limit) |
| C5 decoder independence (LODO A1-vs-V) | ≥ 0.70 for every held-out decoder | SDXL 0.635, PixArt 0.662, SD3.5 0.598 | 0.644 / 0.669 / 0.576 | 0.645 / 0.639 / 0.602 | **FAIL** |
| C6 JPEG history | H0 and H2 AUC ≥ H1 − 0.10 | 0.604 / 0.602 vs 0.603 | 0.612 / 0.617 vs 0.608 | 0.611 / 0.614 vs 0.612 | **PASS** |

On the training photos, the F2 probe on A vs F stays at 0.845–0.859. This reproduces the F2 gate failure: no change to the gate, and no claim that it has changed.

**Hypotheses** (photo bootstrap B = 2000; p is the maximum over seeds; Holm correction over 3):

| Hypothesis | Raw p | Holm p | Decision |
|---|---|---|---|
| H2: aligned A1-vs-V AUC > 0.5 on validation | 0.0030 | 0.0030 | rejected H0 |
| H3: aligned model's A-vs-F AUC > 0.5 | 0.0005 | 0.0015 | rejected H0 |
| H4: aligned model's blur-FPR increase < F2-only's | 0.0005 | 0.0015 | rejected H0; Δ CIs [−0.68, −0.32], [−0.75, −0.32], [−0.57, −0.21] |

0.0005 is the smallest p the bootstrap can give.

## 4. Decoder independence and JPEG history (item 8)

**Leave-one-decoder-out on the training photos** (CLIP; A1-vs-V AUC / A-vs-F AUC):

| Held out | Train / test photos | Aligned (TV) | F2-only (TF) |
|---|---|---|---|
| SDXL VAE | 73 / 46 | 0.64 / 0.78–0.84 | 0.61–0.65 / 0.96–0.97 |
| PixArt VAE | 80 / 39 | 0.64–0.67 / 0.76–0.85 | 0.60 / 0.99 |
| SD3.5 VAE (16-ch) | 85 / 34 | 0.58–0.60 / 0.83–0.92 | 0.52–0.54 / 0.95–0.96 |
| 4-channel family (SDXL + PixArt), trained on SD3.5 only | 34 / 85 | 0.56–0.59 / **0.63–0.65** | 0.60–0.65 / 0.95–0.96 |

**What it shows:**
* The aligned model's weak VAE signal is roughly equal across decoders. Its transfer to F2 depends on the training decoder family: an SD3.5-only model barely transfers to SDXL- and PixArt-generated images.
* The F2-only model's transfer is decoder-agnostic, consistent with a generic cue (smoothness) rather than a decoder trace.
* Per generator on validation (aligned CLIP, mean of seeds):

  | Generator | E-AF | A1 vs V |
  |---|---|---|
  | SDXL | 0.77 | 0.68 |
  | PixArt | 0.86 | 0.61 |
  | SD3.5 | 0.95 | 0.66 |

**JPEG history.** The test pairs differ only in compression history:
* H1 (A1 vs V): same JPEG history;
* H0 (A vs V): as stored;
* H2 (A vs Vp): no compression on V.

All three agree within ±0.015 on every seed, for both training conditions (TV and TV_H0). The diagnostic TV_H0 model is not better than TV. **No JPEG-container or double-compression shortcut was found.** This is a useful negative control for the future dataset.

## 5. Smoothness dependence and robustness (item 9)
**Smoothness stress tests on validation**:
* ST-A = authentic photos blurred (σ 0.8) or downscaled (× 0.5), so they become smoother but stay real. The table gives the FPR increase at τ.
* ST-F = F2 images with noise σ 2 added. The table gives the TPR, clean → noisy.

| Model | Blur | Downscale × 0.5 | Noise on F2 (TPR) |
|---|---|---|---|
| F2-only CLIP | **+0.583** | +0.309 | 0.905 → 0.809 |
| Full hybrid CLIP | +0.440 | +0.250 | 0.821 → 0.679 |
| Count-matched hybrid CLIP | +0.476 | +0.202 | 0.786 → 0.691 |
| Aligned CLIP | +0.107 | +0.012 | 0.262 → 0.226 |
| F2-only DINOv2 | +0.036 | +0.012 | 0.571 → 0.512 |
| Hybrids DINOv2 | −0.01 to +0.04 | ≤ 0.02 | ≈ unchanged |
| Aligned DINOv2 | 0.000 | 0.000 | 0.060 → 0.071 |

* With F2-only CLIP, **after a mild blur, 61–82% of authentic photos are flagged as AI** (17–23 of 28), against 7–21% unblurred. That is direct evidence that the F2-only CLIP detector relies on the smoothness shortcut found by the F gate.
* Aligned training removes most of that dependence.
* Within-class Spearman ρ between score and sharpness (training out-of-fold): F2-only CLIP −0.32; aligned CLIP −0.33 on authentic photos but ≈ 0 on F2.
  * The aligned model still ranks blurrier authentic photos slightly higher, so its F2 transfer may partly ride on smoothness.
  * This is why C4 is borderline rather than clean.

**Robustness** (held-out degradations applied to both classes; E-AF AUC; mean over seeds):

| Model | Blur 0.8 | JPEG 60 | Downscale 0.75 | Clean |
|---|---|---|---|---|
| F2-only CLIP | 0.85 | 0.92 | 0.88 | 0.945 |
| F2-only DINOv2 | 0.84 | 0.84 | 0.84 | 0.852 |
| Full hybrid CLIP | 0.82 | 0.89 | 0.89 | 0.941 |
| Aligned CLIP | 0.71 | 0.78 | 0.77 | 0.854 |

The VAE-trace AUC under the same degradations: 0.50–0.60 for every model.

## 6. Exploratory results, outside every rule (item 10)
### 6.1 FLUX.1-schnell (55 photos; unseen generator and decoder)
| Model | E-AF AUC (mean) | TPR / FPR at τ (mean) | Confusions (seeds 0 / 1 / 2) | FLUX-VAE A1-vs-V AUC |
|---|---|---|---|---|
| F2-only CLIP | 0.918 | 0.80 / 0.14 | 45/10/10/45; 46/9/8/47; 41/14/5/50 | 0.54 |
| F2-only DINOv2 | 0.879 | 0.51 / 0.05 | 29/26/2/53; 29/26/3/52; 26/29/4/51 | 0.50 |
| Full hybrid CLIP | 0.897 | 0.65 / 0.09 | 38/17/4/51; 35/20/6/49; 35/20/5/50 | 0.58 |
| Count-matched hybrid CLIP | 0.883 | 0.64 / 0.09 | 32/23/5/50; 38/17/6/49; 35/20/3/52 | 0.56 |
| Aligned CLIP | 0.793 | 0.24 / 0.05 | 27/28/6/49; 7/48/3/52; 6/49/0/55 | 0.60 |
| Aligned DINOv2 | 0.583 | 0.05 / 0.04 | 9/46/6/49; 0/55/0/55; 0/55/0/55 | 0.52 |

**Results:**
* All F2-trained models transfer to FLUX.
* The aligned model transfers less well and is unstable across seeds.
* The FLUX VAE trace is invisible to frozen features.

### 6.2 TGIF SD2 inpainting (40 full-regeneration "fr" + 40 spliced "sp"; global detection only; domain-confounded)
| Model | sd2-fr AUC / TPR / FPR | sd2-sp AUC / TPR / FPR |
|---|---|---|
| F2-only CLIP | 0.71 / 0.31 / 0.07 | 0.51 / 0.14 / 0.14 |
| Aligned CLIP | 0.75 / 0.09 / **0.00** | 0.53 / 0.08 / 0.06 |
| Full hybrid CLIP | **0.78** / 0.21 / 0.03 | 0.52 / 0.11 / 0.10 |
| Count-matched hybrid CLIP | 0.74 / 0.28 / 0.08 | 0.51 / 0.15 / 0.14 |
| F2-only DINOv2 | 0.59 / 0.03 / 0.03 | 0.51 / 0.00 / 0.00 |
| Aligned DINOv2 | 0.62 / 0.07 / 0.04 | 0.50 / 0.03 / 0.02 |

* **Mask-area bins:** for sd2-fr, the 10–30% mask bin reaches 0.86–0.92 with CLIP.
* **sd2-fr:** the whole image passes through the SD2 VAE, so the aligned and hybrid models' VAE-sensitivity helps a little (0.75–0.78 vs 0.71).
* **sd2-sp:** only the edited region is AI. **Every global model is at chance (0.50–0.53).** This is direct evidence that partial edits need a localisation or reference-aware branch, not a global classifier.
* TGIF was used only as exploratory evaluation. These are the same sd2 images whose exposure in R3-D8 is recorded in `R3D8_EXPOSED_RESERVED_SAMPLES.json`; SDXL-fr and PS-sp stayed excluded.

## 7. The verdict (item 11)
The pre-registered rule: **NOT SUPPORTED if C1 or C2 fails; SUPPORTED only if C1–C6 all pass; otherwise PARTIAL.**

C1 passes, **C2 fails on all three seeds**, so the verdict is **NOT SUPPORTED**, independent of C3–C6.

**What NOT SUPPORTED means here:**
* With frozen CLIP or DINOv2 features and a linear head, training on authentic-vs-VAE-reconstruction pairs does not learn a VAE trace strong enough (≥ 0.75) to be a defensible primary training signal on this pilot.
* It also does not transfer reliably to F2 at the frozen operating point (C3), across decoder families (C5), or with the required absolute blur robustness (C4).

**What it does not mean:**
1. It does not show that aligned pairs are useless:
   * H2–H4 are significant;
   * the aligned model transfers above chance to F2 (0.82–0.90) with 0/84 false positives;
   * it is far less blur-dependent than F2-only training.
2. It does not show that the VAE trace is undetectable. It shows that **frozen semantic embeddings and global image statistics do not carry it**:
   * CLIP / DINOv2: 0.59–0.64;
   * probe-10 / probe-R: 0.57–0.61;
   * after the view pipeline: crop/resize, then JPEG q 70–95.
3. It does not change the F2 gate, CP2 or Phase 3.

**Did aligned or hybrid training provide scientifically defensible transfer while reducing shortcut dependence?**
* **Aligned-only:** reduced shortcut dependence, with weak and decoder-dependent transfer. **Not sufficient.**
* **Hybrid:** kept F2-level transfer and reduced blur dependence only modestly (−10 to −14 points). **Not sufficient.**

## 8. Signals suitable for the AI-aware AAWF framework (item 12)
"Suitable" means a candidate input to the fusion, to be validated later; none is approved for training.

| Signal | Evidence | Strength | Failure mode | Suggested AAWF role |
|---|---|---|---|---|
| F2-trained CLIP global score | E-AF 0.945, FLUX 0.918 | highest clean AUC | false positives on smooth or blurred authentic photos (+58 points); threshold drifts (5% → 15.5%) | clean-condition branch, **down-weighted when blur, denoising or downscaling is detected** |
| F2-trained DINOv2 global score | E-AF 0.85, stable 0.84 under all three degradations; FLUX 0.88 | robust | lower TPR at τ (0.57) | degradation-robust branch; up-weighted under attack |
| Aligned (VAE-trace) CLIP score | 0/84 FP; E-AF 0.82–0.90; TGIF-fr 0.75 at 0 FPR | high-precision, low-recall cue | decoder-family dependent; weak on its own task | confirmatory or high-specificity indicator, not a primary decision |
| Disagreement between CLIP and DINOv2 branches | CLIP flips under blur, DINOv2 does not | — | to be measured | **attack/degradation indicator**: the core AAWF weighting idea |
| JPEG-history features | H0 = H1 = H2 | no label information | — | safe to normalise away; not a detection signal |
| Global models on spliced edits | 0.50–0.53 | none | — | **a localisation / reference-aware branch is mandatory** for partially AI-edited images |

This matches AAWF's premise directly: **the best branch depends on the attack or degradation condition.** CLIP is best clean but collapses into false positives under blur; DINOv2 holds. That is an empirical motivation for attack-adaptive weights, measured on our own data.

**Next AAWF-relevant measurement** (proposal, not implemented): a frozen-score fusion study on the existing R3-D9 validation scores. No new features or images; estimate weights per degradation condition. See §10, option B.

The **AAWF separation** is kept: AI involvement, reference derivation and ownership stay separate. VAE reconstructions are a proxy class. R3-D9 assessed global detection only.

## 9. Is a trainable low-level forensic representation the justified next direction? (item 13)
**Evidence from this run that the bottleneck is the representation, not the data:**
1. On the same aligned pairs, frozen CLIP and DINOv2 reach only 0.57–0.64, and two families of handcrafted global statistics (probe-10, probe-R) reach 0.57–0.61. Neither semantic nor global-statistical features carry the trace.
2. CLIP chose the unresampled native crop over the resampled tile in every case, a hint that pixel-level detail matters.
3. Our view pipeline applies JPEG q 70–95 to every image (deliberately, to remove container shortcuts; C6 confirms it worked). That may also attenuate a fine decoder trace. **Untested:** whether the trace survives that view JPEG.

**Literature:**
* **Rajan et al., ICLR 2025:** the aligned-pair approach with a **ResNet-50 fine-tuned end-to-end**, with random JPEG as a training augmentation. They report that their detector degrades more gradually than Corvi et al.'s under downsampling.
  * Their baselines include **linear probes on frozen CLIP** (Ojha et al.), which generalised poorly (e.g. 17.8% accuracy on SD images for the ProGAN-trained probe).
  * Our negative frozen-feature result is therefore consistent with the literature, and does not contradict the aligned-pair idea.
* **AEROBLADE** (Ricker, Lukovnikov, Fischer, CVPR 2024): training-free. LDM autoencoders reconstruct generated images more accurately than real ones, so reconstruction distance is a detection signal; the authors also report localisation of inpainted regions.
  * CPU-feasible.
  * Needs the decoder to be available, so it is a known-decoder indicator, not universal.
* **NPR** (Tan et al., CVPR 2024): neighbouring-pixel relationships from generator up-sampling layers, reported to generalise across 28 GAN and diffusion generators. A small trainable model aimed at exactly the decoder up-sampling trace.
* **Corvi et al., ICASSP 2023:** diffusion images leave forensic traces; detectors must be evaluated under social-network compression and resizing.

**Assessment.** A trainable CNN or a low-level residual / frequency representation is a **scientifically justified** next direction, with five conditions:
1. **Trace survival first.** Measure whether the A1-vs-V difference survives the view JPEG and resampling, before training anything.
2. **Decoder generality.** C5 shows decoder-family dependence. Any trained model must be tested leave-one-decoder-family-out, plus on FLUX.
3. **Small data.** 119 training photos. Patch-level training with photo-grouped splits is necessary; overfitting is the main risk. A larger aligned set would need VAE reconstructions of more existing source photos. That is new image generation, so it is your decision (about 1 h on a T4 for 4,800 × 3 VAEs, R3-D8 report §8.1).
4. **Fragility.** Low-level traces are known to be vulnerable to resizing and recompression. This would be a complementary branch to the robust DINOv2 score, not a replacement, which suits AAWF.
5. **Compute.** Training a CNN is GPU work, and arguably Phase-3-like. It needs your explicit approval and the free Colab T4.

**Ranked options** (none implemented):

| Option | What | Compute | New images | Risk |
|---|---|---|---|---|
| D10-a: trace-survival and residual-probe diagnostic | On existing S/C images: noise-residual and spectral features (high-pass residual statistics, azimuthal spectrum, NPR-style neighbour differences) with linear probes; with and without the view JPEG, native resolution; grouped CV; frozen rules as in R3-D9 | CPU, about 1 h | none | low |
| D10-b: AEROBLADE-style reconstruction distance | Re-encode each image through the three training VAEs and measure the distance (LPIPS / L2); evaluate the score as a known-decoder indicator | CPU slow / T4 fast | transient reconstructions only (not stored as a dataset); needs your ruling | low–medium |
| D10-c: small trainable patch CNN (NPR-style or ResNet-50 fine-tune, Rajan setup) on aligned pairs | Train on S patches; LODO; transfer to F2 / FLUX / TGIF | T4 GPU | none for the pilot | medium (overfitting, training scope) |

**Recommended order:** D10-a, then a decision, then D10-b and/or D10-c. Only if D10-a shows that the trace survives the view pipeline does a trainable model have a defensible target.

## 10. Recommended next steps (for your review; nothing started)
1. **Accept R3-D9 as COMPLETED, NOT SUPPORTED** with the positive secondary findings: H2–H4 significant, C6 clean, the aligned model's blur robustness, and DINOv2 robustness.
2. **Option A: D10-a trace-survival / low-level probe** (CPU, no images). This answers item 13 empirically before any training.
3. **Option B: AAWF frozen-score fusion pilot** (CPU, no images, no new features). Fuse the frozen CLIP-F2, DINOv2-F2 and aligned-CLIP scores already computed. Learn condition-specific weights on the training photos only (clean / blur / downscale / JPEG); evaluate on validation and FLUX.
   * This is the most direct step for the AAWF objective.
   * Caveat: the R3-D9 validation photos have now been seen once. A fusion pilot must either pre-register on them as a second look, with that stated, or wait for fresh data.
4. **Option C: decide the role of the F2 gate** (R3-D8 report §8.7; still open). R3-D9 adds evidence: F2-only training does exploit smoothness (+58-point blur FPR). This supports keeping the gate, or adding a pre-registered detector robustness requirement.
5. **Partial edits:** TGIF-sp at chance confirms that a localisation branch must be designed separately (later; GPU).

The following stay deferred: blockchain integration, CP2, Phase 3, test candidates, new image generation and threshold changes.

## 11. Limitations
* **Small validation set:** 28 photos. FPR resolution is 3.6 points; a 0/28 FPR still has an upper bound of 12.1%. Several criterion outcomes (C4: 4 vs ≤ 2.8 FPs) hinge on 1–2 photos.
* **Decoders:** three training decoders in two architecture families; SD3.5 vs FLUX weights not compared.
* **Model types:** frozen features with linear heads only. The conclusions are about these representations, not about aligned pairs in general.
* **Proxy class:** V is a proxy, not real generated content.
* **C2–C6 thresholds:** pilot-level and provisional.
* **TGIF:** domain-confounded and exploratory.
* **Timestamps:** the lock-before-validation order is guaranteed by code, not by the downloaded file timestamps.
* **Literature:** summaries reflect the papers' own claims. For Rajan et al., the architecture and the baseline numbers were checked on the arXiv HTML on 2026-11-26.

## Sources
* [Rajan, Ojha, Schloesser, Lee, *Aligned Datasets Improve Detection of Latent Diffusion-Generated Images*, ICLR 2025 (arXiv 2410.11835)](https://arxiv.org/abs/2410.11835)
* [Ricker, Lukovnikov, Fischer, *AEROBLADE*, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Ricker_AEROBLADE_Training-Free_Detection_of_Latent_Diffusion_Images_Using_Autoencoder_Reconstruction_CVPR_2024_paper.html); code: [github.com/jonasricker/aeroblade](https://github.com/jonasricker/aeroblade)
* [Tan et al., *Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection* (NPR), CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html)
* [Corvi et al., *On the detection of synthetic images generated by diffusion models*, ICASSP 2023 (arXiv 2211.00680)](https://arxiv.org/abs/2211.00680)
* Earlier sources (Guillaro et al., B-Free, CVPR 2025; Ojha et al., CVPR 2023; Cozzolino et al., CVPRW 2024): see `reports/PHASE2_R3D8_VALIDATION.md`.
