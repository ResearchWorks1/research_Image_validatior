# R3-D10-b: AEROBLADE-style reconstruction-distance follow-up. METHODOLOGY NOTE for separate approval

* **Status:** NOT APPROVED, NOT IMPLEMENTED (Decision 4, 2026-11-26).
* **When it becomes eligible:** only if R3-D10-a gives a scientifically justified reason (R3-D10-a v2 §6.3), and only after your separate approval.
* Nothing here changes CP2, Phase 3, the F2 gate, splits or thresholds.

## 1. Method (Ricker, Lukovnikov, Fischer, CVPR 2024; details checked on arXiv 2401.17879 on 2026-11-26)
* **Idea:** latent-diffusion autoencoders (AEs) reconstruct images that their own decoder produced more accurately than real photos.
* **Score:** ΔAE(x) = min over k of LPIPS₂(x, D_k(E_k(x))).
  * D_k(E_k(x)) is **one** encode–decode pass through AE k; no denoising (the paper found iterative variants did not help).
  * LPIPS₂ is the second VGG16 LPIPS layer, which the authors found most informative.
  * The minimum over several AEs makes the score usable without knowing the generator, and the argmin attributes the image to an AE.
* **Localisation:** the spatial LPIPS map shows inpainted regions qualitatively (the paper's claim). That is relevant to the future local head.
* **Training:** none. A threshold or logistic calibration is fitted on S only.

## 2. Proposed protocol (if approved)
| Item | Plan |
|---|---|
| AEs | SDXL VAE (`stabilityai/stable-diffusion-xl-base-1.0`, pinned), PixArt-Σ VAE (separate weights, verified by the tensor check), SD3.5-medium VAE (16-channel). FLUX VAE **for exploratory evaluation only** (held-out decoder) |
| Inputs | existing images only: A1, V, F_e1 (+ the R3-D10-a matched variants); S for calibration and criteria; C as a second look; X (FLUX) exploratory. **Reconstructions are transient** (computed in memory, never stored as a dataset); only distances and low-resolution LPIPS maps are saved |
| Matched history | primary comparison A1 vs F_e1 and A1 vs V at L1 (E1), as in R3-D10-a. Lossless comparisons diagnostic only |
| Circularity control | V_k = D_k(E_k(A)) is **by construction** close to a fixed point of AE k, so A1 vs V on the **same** AE is trivially separable and never a criterion. Criteria use (a) **fully generated F2** and (b) **cross-AE** pairs (V from decoder j scored with the other AEs) |
| Reported | per-AE and min-over-AE AUC; attribution accuracy (argmin vs true decoder); SDXL separately (resampled F2); robustness under the approved conditions; FPR on degraded authentic images; LPIPS-map inside vs outside the mask on TGIF sd2 (exploratory) |
| Criteria | to be pre-registered in a full design (numbers in the R3-D10-a / F1 style) after your approval |

## 3. Resources and model access
| Item | Requirement |
|---|---|
| Compute | per pass (encode + decode, 512 × 512) about 3–8 s on a Colab CPU, or about 0.1–0.3 s on a T4. About 2 k passes (S, C, X × 3–4 AEs) → **about 2–4 h CPU or about 15 min on a T4** |
| Memory | about 4–6 GB RAM (one VAE at a time, fp32 on CPU) |
| Model access | SDXL and PixArt VAEs: public. They are already cached on the laptop (`experiments/r3d9/laptop/hf_vae`, 958 MB, retained per Decision 5), and Colab re-downloads them. **SD3.5-medium and FLUX.1 repositories are gated:** licence acceptance on Hugging Face plus `HF_TOKEN` **only in Colab Secrets**, never written to files or logs |
| LPIPS | `lpips` package (pinned) with VGG16 ImageNet weights from torchvision (public); versions recorded |
| Drive | under 100 MB (distances, maps at reduced resolution, reports) |

## 4. Expected limitations
* **Known-decoder detector:** it needs access to the AE family that produced the image. Closed generators (or unseen AEs) are covered only to the extent that a public AE behaves similarly, as with the paper's use of SD2's AE for Midjourney.
* **Post-processing sensitivity:** the authors report that robustness to JPEG, cropping, blur and noise depends on the dataset and LPIPS layer, and that a perturbation-trained detector (Corvi et al.) was more robust. Our JPEG view pipeline and degraded conditions must therefore be tested explicitly.
* **SDXL F2 resampling** (×0.49–0.63) moves those images away from the decoder's output manifold and will weaken detection. It is reported separately.
* **No lossless authentic images:** COCO JPEG history is a confounder; matched E1 is mandatory.
* **Circularity** on V (§2) and **small data** (119 / 28 photos).
* **Compute** is the heaviest of the CPU options; a free T4 is the practical route (inference only, no training).
* **AAWF role:** a high-specificity, decoder-attributing branch with its own reliability row, gated by the estimated JPEG quality. It is not a universal detector.
