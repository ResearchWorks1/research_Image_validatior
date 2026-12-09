# R3-D10-a low-level forensic trace investigation (supporting): scientific validation report

**Clarification (2026-11-26):** the smoothness independence of the low-level trace remains **INCONCLUSIVE** (L2: kernel control 0.72–0.74 > 0.60). No statement in this report should be read as showing that the trace is independent of smoothness.

**Reviewed 2026-11-26.**
* Source: `data/incoming/r3d10a_lowlevel/` (416 files, 32 MB). Review record: `data/colab_runs/r3d10a_review/`.
* **Frozen verdict: TRACE NOT SUPPORTED**, qualified **DEGRADATION-SENSITIVE** and **INCONCLUSIVE CONTROL**.
* Nothing retuned. No CNN, AEROBLADE, CP2 or Phase 3 approval follows from it.

Terms:
* **S** = 119 training photos, source-grouped nested CV; 3 crop seeds; every seed required.
* **A1** = authentic re-encoded with the source's own JPEG tables; **V** = its VAE reconstruction (same E1 history).
* **LL** = the main low-level model (R1 + R2 + S1 + F1 + T1, 152 dimensions).

## 0. Summary
1. **Integrity: complete and verified.**
   * Config byte-identical (`cfe14755…`); package `6769879a…`; freeze `2a1dfca5…` verified.
   * 119 / 28 / 55 photo feature files present.
   * The verdict was recomputed independently. Refitting M1 from the raw features reproduces 0.8480 against the stored 0.8479 (last-digit numerical difference across environments).
2. **A strong, decoder-general low-level trace exists at matched JPEG history.**
   * M1 AUC **0.848 / 0.868 / 0.853** (CI lower ≥ 0.81).
   * It beats 999 grouped permutations on every seed: p = 0.001, the minimum possible; the null's 99th percentile is about 0.58.
   * It generalises across held-out decoders (0.81–0.88) and architecture families (0.73–0.85).
   * It is **not a JPEG-grid artefact**: D8 alone is 0.61.
3. **But it does not survive our JPEG view pipeline** (L3 FAIL): Vn 0.61–0.65, Vg 0.62–0.65. It also collapses under blur and downscaling (L6 FAIL: AUC 0.52–0.57, authentic FPR increase up to +25 points).
4. **Smoothness independence is not established** (L2 INCONCLUSIVE).
   * Symmetric matching worked for 119 of 119 photos, and the matched-pair trace is strong (M2b 0.85–0.88).
   * But the **kernel control** (same authentic photo blurred with σ_A vs σ_V) is itself separable at 0.72–0.74 > 0.60. The features detect the blur-strength difference (mean σ_A − σ_V = 0.067), so the matched result cannot be attributed to the VAE alone.
5. **Transfer to fully generated F2 is real but misses one criterion** (L4 FAIL on one seed). PixArt + SD3.5 AUC is 0.80 / 0.78 / 0.76 and TPR 0.52 / 0.60 / 0.42, but the FPR on seed 1 is 0.151 > 0.10.
6. **Decision:**
   * A trainable CNN is **not justified** on this evidence: the smoothness control is inconclusive and the trace is JPEG-fragile.
   * An **AEROBLADE-style native-resolution, known-decoder investigation is scientifically justified as the next low-level step**, if you approve it separately (design §6.3: "JPEG-fragile → D10-b first"). It must include a better smoothness/kernel control.

## 1. Verification
| Check | Result |
|---|---|
| Completeness | features S 238 (119 × npz + match), C 56, X 110; S/C/X/E results, verdict, final models, report present; TGIF ran (no E_failed) |
| Config / package | byte-identical; package `6769879a…` recorded; laptop_dryrun False |
| Freeze | locked 2026-11-26 15:43:09 UTC before C, X and TGIF; S_results, verdict and final-model hashes verify |
| Recomputation | criteria and verdict recomputed from stored per-seed results: identical; M1 seed 0 refit from features 0.8480 vs 0.8479 |
| Evidence | Run 3 92/92, R3-D8 180/180, Run 2 13/13, R3-D9 96/96; packages intact |

## 2. Criteria L1–L8
| Criterion | Seed 0 | Seed 1 | Seed 2 | Result |
|---|---|---|---|---|
| **L1** M1 AUC ≥ 0.75, CI lower ≥ 0.65 | 0.848 [0.810, 0.886] | 0.868 [0.830, 0.907] | 0.853 [0.815, 0.892] | **PASS** |
| **L2** matched ≥ 0.70 (CI ≥ 0.55); original on matched ≥ 0.60; blur FPR increase ≤ 0.10; kernel ≤ 0.60; ≥ 80 matched | M2b 0.854 [0.814, 0.895]; M2a 0.816; M3 **+0.328**; **kernel 0.723** | 0.884; 0.863; **+0.118**; **0.742** | 0.863; 0.847; +0.076; **0.721** | **INCONCLUSIVE** (kernel control; M3 also fails on 2 seeds) |
| **L3** Vn AUC ≥ 0.70, CI ≥ 0.55 | 0.613 [0.566, 0.660] | 0.646 | 0.617 | **FAIL** (Vg 0.62–0.65) |
| **L4** PixArt + SD3.5: AUC ≥ 0.75, CI ≥ 0.60, TPR ≥ 0.40, FPR ≤ 0.10 | 0.800 [0.722, 0.871], TPR 0.521, FPR 0.041 ✓ | 0.778 [0.696, 0.852], 0.603, **0.151** ✗ | 0.756 [0.674, 0.837], 0.425, 0.041 ✓ | **FAIL** (seed 1, FPR) |
| **L5** each held-out decoder ≥ 0.65; families ≥ 0.60 | SDXL 0.806, PixArt 0.869, SD3.5 0.826; 4→16 0.802, 16→4 0.735 | 0.835 / 0.880 / 0.858; 0.852 / 0.786 | 0.827 / 0.826 / 0.853; 0.848 / 0.764 | **PASS** |
| **L6** each condition: AUC ≥ 0.65, FPR increase ≤ 0.10, absolute FPR ≤ 0.15 | blur0.8 0.547 / +0.235 / 0.311; down0.5 0.568 / +0.252 / 0.328 | blur0.8 0.520 / +0.135; down0.5 0.535 / +0.143 | blur0.8 0.571 / +0.202; down0.5 0.541 / +0.193 | **FAIL**: every condition is below 0.65 AUC except noise and jpeg80 on some seeds |
| **L7** grouped permutation p ≤ 0.01 (999) | observed 0.844, null 99th 0.580, **p 0.001** | 0.882, 0.584, **0.001** | 0.855, 0.583, **0.001** | **PASS** (p at resolution 0.001) |
| **L8** AUC(D8) − AUC(LL) ≤ 0.05 | 0.618 − 0.848 | 0.615 − 0.868 | 0.608 − 0.853 | **PASS** (diagnostic evidence only, never proof of JPEG independence) |

**Hypotheses** (Holm over 4, p = max over seeds):

| Hypothesis | p_Holm | Decision |
|---|---|---|
| T1 trace > 0.5 | 0.002 | rejected |
| T2 matched > 0.5 | 0.002 | rejected |
| T3 F2 transfer > 0.5 | 0.002 | rejected |
| T4 Vn survival > 0.5 | 0.002 | rejected |

T4 is significant but small: 0.61–0.65.

**Verdict logic:** L2 is not passed, so neither SUPPORTED nor PARTIAL is possible → TRACE NOT SUPPORTED.
* Qualifiers: DEGRADATION-SENSITIVE (L6), INCONCLUSIVE CONTROL (L2).
* L5 passed, so it is **not** decoder-dependent.

## 3. Feature families (M9, A1 vs V at L1; matched S_A vs S_V)
| Family | AUC (seeds 0 / 1 / 2) | Matched AUC |
|---|---|---|
| **R1 noise residual** | 0.766 / 0.776 / 0.777 | **0.831 / 0.811 / 0.835** |
| **F1 residual spectrum** (Laplacian) | 0.777 / 0.802 / 0.765 | 0.749 / 0.754 / 0.771 |
| R2 co-occurrence | 0.662 / 0.673 / 0.710 | 0.702 / 0.712 / 0.721 |
| S1 NPR (neighbouring-pixel) | 0.651 / 0.666 / 0.632 | 0.644 / 0.668 / 0.658 |
| T1 local texture | 0.584 / 0.602 / 0.605 | 0.615 / 0.646 / 0.630 |
| D8 (diagnostic, period 8) | 0.618 / 0.615 / 0.608 | — |
| **LL combined** | **0.848 / 0.868 / 0.853** | 0.854 / 0.884 / 0.863 |

* The trace is carried mainly by **noise-residual statistics and the residual spectrum**. NPR and texture-contrast features are weak here.
* **Where it lives (M12):** crop-level AUC is 0.77–0.79 in low-residual-energy crops and 0.87–0.88 in high-energy (textured) crops. The VAE trace is most visible in detailed regions.
* **L0 diagnostic** (lossless PNG vs JPEG authentic): 0.98–1.00. This is the JPEG-lattice confound, as documented, and is never used for claims.

## 4. JPEG survival and robustness
| Condition | AUC (seeds) | Authentic FPR increase |
|---|---|---|
| L1 native, matched E1 | 0.85–0.87 | — |
| L2 Vn (224 crop + JPEG q 70–95) | 0.61–0.65 | — |
| L2g Vg (512 resample + JPEG) | 0.62–0.65 | — |
| L3 jpeg60 / jpeg80 (then Vn) | 0.58–0.62 / 0.61–0.66 | −0.02 to +0.04 |
| L3 noise σ 2 / 4 | 0.63–0.64 / 0.62–0.65 | ≤ 0 |
| L3 blur σ 0.4 / 0.8 | 0.59–0.64 / **0.52–0.57** | +0.00–0.03 / **+0.13–0.24** |
| L3 down ×0.5 / ×0.75 | **0.54–0.57** / 0.57–0.58 | **+0.14–0.25** / +0.09–0.18 |

**The trace survives JPEG only weakly** (about 0.85 → 0.63, mostly lost at the view step), and it is destroyed by blur and downscaling. Those degradations also push authentic photos towards "VAE".

## 5. Smoothness matching and kernel control (L2)
| Item | Result |
|---|---|
| Matched | **119 / 119** (SDXL 46/46, PixArt 39/39, SD3.5 34/34). No unmatched photos, so **no selection bias from exclusion** |
| hf means | A1 0.290, V 0.270 (all matched) |
| σ_A | mean 0.467 (0.40: 14; 0.45: 54; 0.50: 47; 0.55: 4) |
| σ_V | 0.40 for 118, 0.45 for 1 |
| Mean σ_A − σ_V | 0.067 |
| M2b (trained on matched pairs) | 0.854 / 0.884 / 0.863: separability persists after equalising hf_ratio, but smoothness independence remains **INCONCLUSIVE** (kernel control) |
| M2a (L1 model on matched pairs) | 0.816 / 0.863 / 0.847 |
| **M2c kernel control** (A1 blurred σ_A vs σ_V) | **0.723 / 0.742 / 0.721 > 0.60** |
| M3 (blurred A1 at τ) | FPR increase **+0.328** / +0.118 / +0.076 (two seeds fail ≤ 0.10) |

**Interpretation:**
* The low-level features are sensitive enough to detect a blur-strength difference of 0.05–0.10 σ on the *same* photo.
* The matched comparison carries a systematic σ difference (the authentic side always needs more blur), so part of M2b's 0.85–0.88 could come from that.
* M2b exceeds the kernel control by about 0.13–0.14 AUC. That is suggestive of a residual non-smoothness trace, but **by the pre-registered rule the control is inconclusive**.
* A follow-up would need σ-equalised matching, for example blurring both sides with the same σ and matching hf by another route, or noise-floor equalisation.

## 6. Decoder and architecture-family generalisation (L5 PASS)
* **Held-out decoder** (A1 vs V): SDXL 0.81–0.84, PixArt 0.83–0.88, SD3.5 0.83–0.86.
* **Held-out decoder, A1 vs F_e1:** 0.72–0.95.
* **Train → test matrix:** 0.68–0.86. The weakest direction is SD3.5 → SDXL (0.68–0.75). The 16-channel → 4-channel direction is weaker (0.73–0.79) than 4 → 16 (0.80–0.85).
* **FLUX** (unseen 16-channel decoder, exploratory): A1 vs V_flux 0.75–0.80; A1 vs F_e1 0.74–0.82 with FPR ≤ 0.055.

## 7. Transfer, second look and TGIF (exploratory parts labelled)
| Item | Result |
|---|---|
| F2 transfer by generator (L1, S out-of-fold): PixArt / SD3.5 | 0.75 / 0.86 (seed 0); 0.70 / 0.87; 0.71 / 0.81 |
| SDXL (**resampled F2**, excluded from L4; reason documented) | 0.93 / 0.87 / 0.87 |
| SDXL F_native (diagnostic, lossless) | 0.71–0.88 |
| F2 transfer at the Vn view | 0.66–0.70 (TPR 0.11–0.23) |
| F2-trained low-level model (M11) | A1 vs F_e1 **0.96**, but A1 vs V only 0.70–0.73, matched 0.67–0.72, and **blur FPR increase +0.87 to +0.91**. A low-level detector trained on F2 is essentially a **smoothness detector**, which confirms the F2 gate failure at the detector level |
| Second look, 28 validation photos (**exploratory**) | M1 0.91–0.94; M2a 0.89–0.92; Vn 0.64–0.67; F2 transfer 0.80–1.00 |
| TGIF sd2-fr global (frozen M1) | **0.80–0.86**. The low-level VAE-passage trace detects full-regeneration inpainting better than the CLIP/DINOv2 fusion (0.71–0.76) |
| TGIF sd2-sp global | 0.50–0.53, chance for global scoring |
| TGIF local (crop logits inside vs outside the mask) | sd2-sp 0.71 / 0.94 / 0.85, but only **5–12 inside crops**: very small n. sd2-fr 0.63–0.75 (28–36 outside crops) |

The local signal is promising for the future local head, but it is not evidence yet.

## 8. Does the evidence justify a trainable CNN, an AEROBLADE-style investigation, or neither?
| Option | Assessment |
|---|---|
| **Trainable CNN (D10-c)** | **Not justified now.** The pre-registered prerequisites were trace exists, smoothness control passes and survival. Only the first holds: L2 is inconclusive and L3/L6 fail. A CNN trained on these pairs risks learning blur-strength and smoothness cues (M2c 0.72; M11 shows exactly that failure for F2). A detected trace alone does not justify a production CNN |
| **AEROBLADE-style (D10-b)** | **Scientifically justified as the next low-level experiment, subject to your separate approval.** The trace is strong at native resolution, decoder-general (L5), not a grid artefact (L8), and JPEG-fragile, which is exactly the case where a native-resolution, known-decoder reconstruction distance is the cheapest direct test (design §6.3). Conditions: a σ-equalised smoothness control; the circularity rule (never V vs its own decoder); a JPEG-quality gate; SDXL F2 reported separately. Methodology and resources are in `docs/PHASE2_R3D10B_AEROBLADE_NOTE.md` (Colab T4 about 15 min or CPU about 2–4 h; gated SD3.5/FLUX VAEs through Colab Secrets) |
| **AAWF use now** | A high-quality-input-only "VAE-passage" indicator (native, uncompressed or lightly compressed): TGIF sd2-fr 0.80–0.86; local sd2-sp signal. It must be gated by estimated JPEG quality and blur, which is exactly what the AAWF reliability mechanism is for |

## 9. Limitations
* **Sample size:** 119 training photos.
* **Matching:** on one statistic (hf_ratio), with a systematic σ difference.
* **Permutation test:** uses a fixed C (documented) and its resolution is 0.001.
* **Features:** handcrafted, so a lower bound on what a CNN could learn.
* **No lossless authentic images.**
* **SDXL transfer** is resampling-confounded.
* **TGIF local counts are tiny.**
* **Criteria** are pilot-level.
