# R3-D10-b: AEROBLADE-style reconstruction-distance investigation (supporting). DESIGN v1, for review

* **Status:** PROPOSED, design only. Not implemented, not executed.
* **Prepared:** 2026-11-26.
* Supersedes the methodology note `docs/PHASE2_R3D10B_AEROBLADE_NOTE.md` (kept).
* **Supporting investigation; not integrated into AAWF-F2** until usefulness is demonstrated.
* **Unchanged:** CP2 NOT APPROVED; Phase 3 NOT APPROVED; F2 gate 0.65; blockchain deferred.

## 1. Motivation
R3-D10-a found:
* a **strong, decoder-general native-resolution low-level VAE trace**: AUC 0.85–0.87; grouped permutation p 0.001; held-out decoders 0.81–0.88;
* which is **destroyed by our JPEG view, blur and resizing**;
* and whose **smoothness independence is INCONCLUSIVE**, because the kernel control was 0.72–0.74: the authentic side always received more blur.

AEROBLADE (Ricker et al., CVPR 2024) measures how well latent-diffusion autoencoders (AEs) reconstruct an image. Generated images lie closer to the decoder's output manifold.

**Question:** does a native-resolution reconstruction distance:
* detect **fully generated** images under matched JPEG history and **equal blur on both classes**;
* **across decoders** (not only with the generator's own AE);
* on an **unseen generator**;
* and does it provide evidence **complementary** to CLIP-F2 and DINOv2?

## 2. Data (existing images only; no image is saved)
| Set | Photos | Role |
|---|---|---|
| S | 119 (SDXL 46, PixArt 39, SD3.5 34) | primary analysis. **Note:** S has shaped earlier designs, so results are exploratory development evidence |
| C | 28 validation photos | exploratory second look (seen before) |
| X | 55 FLUX photos | exploratory unseen-generator transfer (seen before in other experiments) |
| T | 28 test candidates | untouched |
| TGIF sd2 | ≤ 40 fr + 40 sp | exploratory local maps only; SDXL-fr and PS-sp never used |

**Image types per photo:**

| Type | Role |
|---|---|
| **A1** = E1(dec A) | authentic, primary negative |
| **F_e1** | fully generated, E1, same tables as A1 (**primary positive, matched JPEG history**) |
| V (E1) | VAE reconstruction of A by the photo's own decoder: **circularity control** (§4.4) |
| F_native (PNG, SDXL only) | diagnostic: SDXL F2 was downscaled |
| **Equal-blur controls** | A1b_σ = E1(blur(dec A, σ)) and Fb_σ = E1(blur(dec F_e1, σ)) for σ ∈ {0.4, 0.8}: the **same σ for both classes** |
| Robustness conditions (both classes, approved family) | jpeg60, jpeg80, down0.5, down0.75 |

Reserved conditions (blur ≥ 1.0, WebP, social chains) are refused.

**Reconstructions are computed in memory and never stored as images.** Only distances, low-resolution distance maps (32 × 32 patch means) and hashes of the inputs are saved. This still means running VAEs on existing images, so it needs your explicit approval.

## 3. Method
* **Autoencoders** (pinned revisions; fp32):

  | AE | Access |
  |---|---|
  | SDXL VAE | public; cached on the laptop |
  | PixArt-Σ VAE | public; different weights from SDXL, tensor-verified |
  | SD3.5-medium VAE (16-channel) | gated: licence + Colab `HF_TOKEN` |
  | FLUX.1 VAE | gated; **held out**: used only for the explicit diagnostic of §4.3 |

* **Distance:** Δ_k(x) = LPIPS₂(x, D_k(E_k(x))). LPIPS second VGG16 layer, as in AEROBLADE (checked on arXiv 2401.17879, 2026-11-26).
  * Computed on the full native image (padded to a multiple of 8, padding excluded from the mean) and on 32 × 32 patch means.
  * One encode/decode pass; no denoising.
* **Scores:** AI-ness = −Δ (lower reconstruction error → more likely generated).

  | Score | Definition | Status |
  |---|---|---|
  | **Cross-decoder (primary)** | s_cross(x) = −min_{k ≠ own(x)} Δ_k(x), where own(x) is the generator / decoder associated with the photo; **the photo's own decoder is excluded** | primary |
  | Known-decoder | s_known(x) = −min_k Δ_k(x) over all non-held-out AEs | reported, **never** used as primary evidence of general capability |
  | Attribution | argmin_k Δ_k on positives | reported |
* **Threshold:** τ = 95th percentile of authentic A1 scores, cross-fitted by grouped 5-fold on S (training-free otherwise). FPR and TPR on S use the held-out folds' thresholds.

## 4. Controls
1. **Matched JPEG history:** the primary comparison is A1 vs F_e1 (same E1 tables). A vs PNG comparisons are diagnostic only (no lossless authentic).
2. **Equal-blur control:** both classes blurred with the **same** σ and re-encoded E1. This removes the σ asymmetry that made R3-D10-a's kernel control inconclusive.
3. **Unseen generator:** FLUX F_e1 scored with s_cross over {SDXL, PixArt, SD3.5} (FLUX AE excluded). A separate diagnostic adds the FLUX AE.
4. **Circularity control:**
   * V_j vs A1 with AE j is trivially separable (V_j is AE j's output) and is **reported only as a sanity bound**, never as evidence.
   * Cross-decoder V_j vs A1 with AEs ≠ j is reported as a "VAE-passage generality" diagnostic.
5. **SDXL:** its F2 was downscaled (×0.49–0.63), moving images off the decoder manifold. It is **reported separately**, F_native is a diagnostic, and it is excluded from the primary criterion.
6. **Comparison with CLIP and DINOv2:**
   * On the same photos and conditions, AUC of the frozen R3-D9 detectors from AAWF-F1's stored out-of-fold scores (A vs F; equivalent conditions blur 0.4 / 0.8, jpeg 60 / 80, down 0.5 / 0.75).
   * **Documented difference:** F1 applied conditions to A (not A1) and passed images through the view; the comparison is therefore approximate.
7. **Complementarity** (exploratory, no criterion):
   * within-class Spearman ρ between s_cross and the CLIP / DINOv2 scores;
   * a post-hoc grouped-CV logistic combination: AUC increment over CLIP + DINOv2, and the worst-condition FPR.

## 5. Experimental matrix
| ID | Comparison | Score | Role |
|---|---|---|---|
| E1 | A1 vs F_e1, PixArt + SD3.5 (73 photos) | s_cross | **primary (B1)** |
| E2 | A1 vs F_e1, SDXL (46) | s_cross; F_native diagnostic | separate |
| E3 | A1b_σ vs Fb_σ, σ 0.4 and 0.8 | s_cross | **equal-blur control (B2)** |
| E4 | A1~c vs F~c, c ∈ {jpeg60, jpeg80, down0.5, down0.75} | s_cross | **robustness (B3)** |
| E5 | FLUX A1 vs F_e1 (55) | s_cross without the FLUX AE; + FLUX AE diagnostic | unseen generator (exploratory, B4) |
| E6 | A1 vs V_j: same AE (sanity) and cross-AE | Δ_j; s_cross | circularity control |
| E7 | all of E1, E3, E4 with s_known | s_known | known-decoder capability (reported) |
| E8 | attribution argmin | — | reported |
| E9 | comparison with CLIP-F2 and DINOv2 (F1 stored scores) | — | reported |
| E10 | complementarity (ρ; post-hoc grouped-CV combination) | — | exploratory |
| E11 | C (28) second look; TGIF sd2 patch maps inside vs outside the mask | — | exploratory |

## 6. Proposed acceptance criteria (exact numbers, for approval; not frozen)
CI = photo-bootstrap 95%, B = 2000. No seeds: deterministic, apart from the cross-fit fold assignment, which is fixed by sha256.

| ID | Criterion | Rule |
|---|---|---|
| **B1** | cross-decoder detection of fully generated images (PixArt + SD3.5) | AUC ≥ **0.75**, CI lower ≥ **0.65**; TPR at τ ≥ **0.40** with FPR ≤ **0.10** |
| **B2** | equal-blur control | for σ = 0.4 and σ = 0.8: AUC ≥ **0.70**; authentic FPR increase (A1b vs A1 at τ) ≤ **0.10** |
| **B3** | robustness | for each of jpeg60, jpeg80, down0.5, down0.75: AUC ≥ **0.65** and authentic FPR increase ≤ **0.10** |
| B4 (qualifying, exploratory) | unseen generator | FLUX s_cross AUC ≥ **0.70** |
| B5 (qualifying) | complementarity | within-class \|ρ\| with CLIP-F2 and with DINOv2 ≤ **0.50** |

**Hypotheses** (one-sided; Holm over 4):

| ID | Hypothesis |
|---|---|
| Q1 | E1 AUC > 0.5 |
| Q2 | E3 (σ 0.8) AUC > 0.5 |
| Q3 | E4 jpeg60 AUC > 0.5 |
| Q4 | E5 FLUX AUC > 0.5 |

**Verdict:**
* **SUPPORTED (exploratory):** B1, B2, B3.
* **PARTIAL:** B1 and B2, with B3 failing (JPEG / resize-sensitive).
* **NOT SUPPORTED:** otherwise, with the sub-label **KNOWN-DECODER ONLY** when s_known meets B1 but s_cross does not.
* B4 and B5 qualify the verdict.
* **No verdict integrates AEROBLADE into AAWF, or approves a CNN, CP2 or Phase 3.** Integration needs a separate design and approval.

## 7. Resources and model access
| Item | Estimate |
|---|---|
| Passes | about 16 images per photo × 4 AEs ≈ 64 VAE passes per photo; S + C + X = 202 photos ≈ **13 k passes** + LPIPS |
| **Colab T4 (recommended; inference only)** | about 0.1–0.2 s per pass at ≤ 640 × 480 → **about 45–90 min** total |
| Colab CPU | about 3–6 s per pass → **11–20 h** for the full matrix (not practical). A CPU-only reduced option (S only, 3 AEs, E1–E3; about 119 × 7 × 3 = 2.5 k passes) takes about 3–4 h |
| RAM / VRAM | one AE at a time: < 6 GB RAM; < 4 GB VRAM |
| Drive | < 50 MB (distances, 32 × 32 maps, reports) in `phase2_store/r3d10b_aeroblade/` |
| Laptop | unit tests (LPIPS on synthetic images; circularity check with the cached SDXL VAE on 2–3 photos, CPU, small) |
| Model access | SDXL and PixArt VAEs public (cached, 958 MB). **SD3.5-medium and FLUX.1 gated:** licence acceptance on Hugging Face and `HF_TOKEN` only in Colab Secrets, never written to files or logs |
| Software | `lpips` (pinned, pip install in Colab) with torchvision VGG16 ImageNet weights; diffusers / transformers pinned; all versions recorded |

## 8. Limitations
* AEROBLADE is a **known-decoder family** method: closed generators are covered only if a public AE behaves similarly.
* The authors report robustness that depends on the dataset and LPIPS layer; JPEG and resizing are expected to hurt.
* **SDXL F2 resampling** confounds SDXL results.
* **No lossless authentic images** exist.
* **Small n:** 73 photos for the primary criterion. C and X have been seen before. S has shaped the design.
* LPIPS uses ImageNet VGG features, which bring a perceptual bias.

## 9. Literature
* Ricker, Lukovnikov, Fischer, *AEROBLADE*, CVPR 2024 (checked);
* Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018 (standard);
* Rajan et al., ICLR 2025 (checked);
* Cozzolino et al., *ZED*, ECCV 2024 (checked; a training-free alternative);
* Wang et al., *DIRE*, ICCV 2023 (standard; diffusion reconstruction error with denoising, which AEROBLADE avoids);
* Corvi et al. ICASSP 2023 (checked).

## 10. Final corrections (approved 2026-11-26) and FROZEN SPECIFICATION
This section supersedes §3–§6 where they differ. The frozen config is `experiments/r3d10b/aawf_r3d10b/resources/config.json` (hash in the delivery note).

**Approvals:**
* T4 GPU execution.
* Gated SD3.5-medium and FLUX.1 VAEs for this experiment only: licence acceptance plus `HF_TOKEN` in Colab Secrets, never written to disk or logs.

### 10.1 Decoder banks and scoring (identical bank for both classes in every comparison)
* **Training AE bank:** 𝔅 = {SDXL, PixArt-Σ, SD3.5}. **FLUX is held out:** never in 𝔅 for its own transfer evaluation; a separate, labelled diagnostic only.
* **Experimental cross-decoder scoring (generality test, primary evidence):** for the photos of generator g, s_cross,g(x) = −min_{k ∈ 𝔅 \ {own(g)}} Δ_k(x).
  * The **same bank** 𝔅 \ {own(g)} scores **both** A1 and F_e1 (and all controls) of those photos.
  * This is an experimental construct: in practice the generator is unknown, so it cannot be applied to a single unknown image.
* **Deployable unknown-generator scoring:** s_deploy(x) = −min_{k ∈ 𝔅} Δ_k(x), with the same full bank for every image regardless of origin.
  * For the training generators it **includes their own decoder**, so on S it is "known-decoder-family" evidence, **never** primary evidence of general capability.
  * For FLUX, s_deploy uses no FLUX AE, so it is a genuine unknown-generator test (exploratory, X).
* **Own-decoder reconstruction** (Δ_own on F_e1 or V): **diagnostic only.**
* **Reported for every comparison:** each individual Δ_k AUC, the min-over-bank scores (s_cross, s_deploy), and attribution (argmin).
* **Equal blur** is a **processing control** (both classes receive the same σ and E1). It is **not** proof of smoothness independence; any such statement is excluded from the verdict.

### 10.2 Thresholds (finite-sample, training folds only)
* AI if s ≥ τ.
* τ is fitted by grouped 5-fold cross-fitting on S (folds = rank of sha256('r3d10b|tau|' + group) mod 5): in each training fold, the per-condition rule τ = nextafter(s₍ₖ₊₁₎, +∞) on **clean A1** authentic scores, with k = ⌊0.10·n⌋ (AAWF-F2 §12.1; α = 0.10, ties never flagged). The held-out fold is scored with it.
* FPR increase = FPR(authentic under the condition) − FPR(clean authentic), both at the same fold τ.

### 10.3 Criteria (exact; S; photo-bootstrap 95% CI, B 2000, seed 0, source-grouped)
| ID | Rule |
|---|---|
| **B1** | s_cross on PixArt + SD3.5 photos (73), A1 vs F_e1: AUC ≥ 0.75 and CI lower ≥ 0.65; TPR at τ ≥ 0.40; FPR at τ ≤ 0.10 |
| **B2** | equal blur σ ∈ {0.4, 0.8}, both classes, s_cross: AUC ≥ 0.70 with CI lower ≥ 0.60 for each σ; FPR increase ≤ 0.10 for each σ |
| **B3** | jpeg60, jpeg80, down0.5, down0.75 (both classes), s_cross: AUC ≥ 0.65 with CI lower ≥ 0.55 for each; FPR increase ≤ 0.10 for each |
| B4 (qualifying, exploratory) | FLUX (X), s_deploy (FLUX AE excluded): AUC ≥ 0.70 |
| B5 (qualifying) | within-class \|Spearman ρ\| between s_cross and each of CLIP-F2 and DINOv2 (matching images and conditions from the AAWF-F1 store) ≤ 0.50 |

SDXL (resampled F2) is reported separately and is never part of B1–B3.

**Hypotheses** (one-sided paired photo bootstrap; Holm over 4, α 0.05):

| ID | Hypothesis |
|---|---|
| Q1 | B1 AUC > 0.5 |
| Q2 | equal-blur σ 0.8 AUC > 0.5 |
| Q3 | jpeg60 AUC > 0.5 |
| Q4 | FLUX s_deploy AUC > 0.5 |

### 10.4 Verdict rules (applied in order)
1. **AEROBLADE-STYLE SUPPORTED (exploratory):** B1, B2, B3 pass.
2. **PARTIAL (JPEG / RESIZE-SENSITIVE):** B1 and B2 pass; B3 fails.
3. **KNOWN-DECODER ONLY:** B1 fails with s_cross, but the deployable bank s_deploy meets the B1 numbers on PixArt + SD3.5.
4. **NOT SUPPORTED:** otherwise.

**Qualifiers:**
* B4 / B5;
* "equal blur is a processing control, not proof of smoothness independence";
* "no integration into AAWF until complementary usefulness is demonstrated in a separate, approved design".

### 10.5 Comparison with CLIP and DINOv2 (matching images and conditions)
* The AAWF-F1 store provides frozen-detector features for **A** (not A1) and F under jpeg60 / 80, down0.5 / 0.75 and blur0.4 / 0.8. Those conditions are applied **before** the view.
* For the matched comparison, R3-D10-b scores **A** and F under the same F1 conditions (in addition to its A1 / F_e1 primary analysis). CLIP-F2 and DINOv2 AUCs come from the F1 out-of-fold scores of the same photos.
* This removes the A vs A1 mismatch noted in v1 §4.6.

### 10.6 Images
* Reconstructions exist **only in memory**. Saved outputs: scalar distances, 32 × 32 patch-mean maps, attribution indices and input hashes.
* **No persistent dataset images are created.** Excluded datasets (TGIF SDXL-fr, PS-sp), reserved conditions and the 28 test candidates are untouched.

### 10.7 Status of implementation
* The configuration is frozen with this section.
* **Implementation and package follow AAWF-F2's delivery, as you prioritised** (see the delivery note).
