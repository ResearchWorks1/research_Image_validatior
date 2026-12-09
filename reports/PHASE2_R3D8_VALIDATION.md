# R3-D8 CPU-only shortcut-mitigation investigation: scientific validation report

**Status: COMPLETED. Exploratory investigation with a NEGATIVE mitigation result** (accepted by the user, 2026-11-25). No treatment met A1–A8. The results and evidence in `data/incoming/r3d8_mitigation/` and `data/colab_runs/r3d8_mitigation_review/` are preserved unchanged.

### Errata (found 2026-11-25 while preparing R3-D9; does not change the outcome)
**E1. Mislabelled local-edit set.**
* The LEP "non-AI" set (`ps-sp`) is **Adobe Firefly generative inpainting, which is AI**: run-2 rows give `edit_kind: ai_spliced`, `generator: adobe_firefly`.
* The R3-D8 design wrongly called it non-AI. Read every "non-AI LEP" number in this report as **Firefly (AI) edits**.
* A8 used only the AI subset (sd2-sp, sd2-fr, sdxl-fr), so selection was not affected by the mislabel.

**E2. Reserved generators used in a diagnostic.**
* `docs/PHASE2_PARTIAL_EDIT_PLAN.md` §4 holds **SDXL-fr and PS-sp (Firefly) out entirely for unseen tests**.
* R3-D8's LEP used 40 **training-split** images of each (never testing, validation or frozen-test groups) to fit a small diagnostic patch probe, and SDXL-fr entered criterion A8.
* No detector was trained on them, and A8 passed for every arm, so no R3-D8 conclusion depends on them.
* It is still a **protocol deviation** (my design error). These variants are excluded from R3-D9, and any future use needs your explicit decision.

**Reviewed 2026-11-25 on the laptop, read-only, from `data\incoming\r3d8_mitigation\` (180 files, 76 MB). Nothing there was modified.**
* Review record: `data\colab_runs\r3d8_mitigation_review\review_record.json` (sha256 of every file, verification, independent recomputation) and `results_table.txt`.
* Status: **EXPLORATORY PILOT**. Nothing here is decision-grade.
* Unchanged throughout: the 0.65 gate, the splits, labels, prompts and seeds. No images were generated. CP2 and Phase 3 are not approved.

## 0. Summary
| Question | Answer |
|---|---|
| Experiment integrity | **PASS**: 82/82 arm-seed evaluations; config, lock and inputs verified; every AUC recomputed from the stored features with a difference of 0.0000 |
| Stage 0 reproduction | **0.8345 [0.7969, 0.8712], exact**, on Colab's different stack (Python 3.13, scikit-learn 1.6.1, Pillow 11.3) |
| Did any treatment meet A1–A8? | **No.** All 31 fail A1 (gate) and A7 (per generator); 28 also fail A2 |
| Best treatment | Training-time blur σ 0.8 (`B0.8-A`): **0.751**, worst seed 0.765; Holm p 0.016. Still above 0.65 |
| Persistent generator | **SDXL**: AUC ≥ 0.88 under every treatment; the 95% CI lower bound is never below 0.81 |
| Conclusion | Within the pre-specified, class-independent grid, the smoothness cue **cannot be brought to the gate**. The reductions that do occur follow the strength of information removal (blur or downscale), and noise-type treatments destroy ELA and noise-inconsistency evidence while barely moving the AUC |
| Recommended next direction | **Aligned (reconstruction-based) authentic/AI pairs**, evaluated with frozen-feature probes, as a CPU-only pilot on existing data first (§8) |

## 1. Verification
**Files and stages:**
* 180 files. `config.json` sha256 = `402f77f8…73a8`, equal to the code that was packaged. `selection_frozen.json` matches its `.sha256` (`2906e710…`).
* Package used: `aawf_r3d8_package.zip`, sha256 `e97d2459…e53e`.
* Inputs: the report's `inputs_verified` equals the laptop resource (11 run-3 files and 1 run-2 file, checksum-checked on Colab before use).
* Settings: `B = 2000`, `ARMS_RUN = None` (all 32 arms), `LEP_ALLOW_MISSING = False`.
* **Completeness:** 82/82 expected (arm, seed) results on S, each with its `.npz`. Nothing is missing and nothing extra.
* **Independent recomputation:** probe-10 out-of-fold AUC was recomputed for all 82 from the stored feature tables, with labels and groups rebuilt from the manifest. Max abs difference **0.0000**.
* **Local-edit data:** 160/160 selected TGIF training images used (40 per variant; 119 with masks under 10%).

**Original data and settings:**
* All 92 run-3 files are unchanged (re-hashed).
* `frozen_test_split.json` (905 rows / 83 photos), `f2_selection.json`, `run3_decisions.json` and `clip_qc.json` are identical to the v10 package.
* The R3-D8 package contains every v10 file byte for byte.

**No leakage into selection:**
* S = 119 training-split pairs of SDXL, PixArt and SD3.5 (`guard_selection`).
* Validation (`C/`) and FLUX (`X/`) contain **only B0**. They were computed after the lock, because the code refuses them without a verified lock.
* The 28 testing_candidate pairs were never loaded.

**Runtime:** 192 min for the 82 selection evaluations on the free CPU runtime.

## 2. Consolidated results (selection set S, 119 pairs; paired baseline B0 = **0.8507 [0.807, 0.893]**)
Reading the table:
* AUC = probe-10 matched, mean over seeds, with the range across seeds.
* ΔAUC CI = paired 95% CI vs B0.
* Generator columns: SDXL / PixArt / SD3.5.
* C = probe-C (CLIP) AUC; B0 = 0.978.
* LEP-AI = local-edit evidence for AI edits; B0 = 0.677 (small regions 0.708).
* ELA r = ELA-map correlation with the untreated tile.
* Noise inconsistency: B0 = 0.938.
* R = probe-R (post-lock diagnostic; B0 = 0.866).

| Arm | Kind | AUC (range) | ΔAUC 95% CI | Holm p | SDXL / PixArt / SD3.5 | C | PSNR | CLIP cos | pHash ≤ 4 | ELA r | LEP-AI | Noise incons. | R | Fails |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0-A | A | 0.835 (0.821–0.846) | [−0.059, −0.002] | 1.00 | 0.91 / 0.83 / 0.74 | 0.97 | 35.7 | 0.998 | 1.00 | 0.46 | = B0 | = B0 | 0.83–0.86 | A1 A2 A7 |
| N1-P | P | 0.856 | [−0.001, 0.012] | 1.00 | 0.94 / 0.87 / 0.77 | 0.97 | 47.8 | 0.998 | 1.00 | 0.51 | 0.681 | 0.445 | 0.865 | A1 A2 A7 |
| N1-A | A | 0.852 | [−0.003, 0.004] | 1.00 | 0.95 / 0.86 / 0.76 | 0.98 | 47.8 | 0.998 | 1.00 | 0.49 | = B0 | = B0 | 0.867 | A1 A2 A7 |
| N2-P | P | 0.857 | [−0.002, 0.015] | 1.00 | 0.95 / 0.88 / 0.76 | 0.96 | 42.1 | 0.991 | 1.00 | 0.27 | 0.685 | 0.287 | 0.861 | A1 A2 A7 |
| N2-A | A | 0.852 | [−0.004, 0.004] | 1.00 | 0.95 / 0.85 / 0.76 | 0.97 | 42.1 | 0.991 | 1.00 | 0.25 | = B0 | = B0 | 0.864 | A1 A2 A7 |
| N4-P | P | 0.853 | [−0.011, 0.016] | 1.00 | 0.94 / 0.89 / 0.75 | 0.95 | 36.2 | 0.969 | 1.00 | 0.09 | 0.688 | 0.107 | 0.852 | A1 A2 A7 |
| N4-A | A | 0.841 (0.837–0.847) | [−0.030, 0.000] | 1.00 | 0.94 / 0.86 / 0.76 | 0.96–0.97 | 36.2 | 0.970 | 1.00 | 0.09 | = B0 | = B0 | 0.862 | A1 A2 A7 |
| N8-P | P | 0.835 | [−0.036, 0.001] | 1.00 | 0.93 / 0.88 / 0.71 | 0.94 | 30.2 | 0.966 | 1.00 | **0.02** | 0.686 | **0.054** | 0.842 | A1 A2 A7 |
| N8-A | A | 0.821 (0.818–0.825) | [−0.058, −0.009] | 0.216 | 0.91 / 0.85 / 0.74 | 0.95–0.97 | 30.2 | 0.964 | 1.00 | 0.02 | = B0 | = B0 | 0.857 | A1 A2 A7 |
| NF2-P | P | 0.850 | [−0.014, 0.013] | 1.00 | 0.94 / 0.87 / 0.76 | 0.97 | 45.3 | 0.999 | 1.00 | 0.45 | 0.688 | 0.223 | 0.863 | A1 A2 A7 |
| NF4-P | P | 0.841 | [−0.027, 0.006] | 1.00 | 0.93 / 0.87 / 0.72 | 0.95 | 37.5 | 0.995 | 1.00 | 0.13 | 0.688 | 0.075 | 0.844 | A1 A2 A7 |
| NF6-P | P | 0.827 | [−0.043, −0.004] | 0.351 | 0.91 / 0.87 / 0.70 | 0.95 | 33.5 | 0.990 | 1.00 | 0.07 | 0.688 | 0.044 | 0.832 | A1 A2 A7 |
| B0.4-P | P | 0.852 | [−0.002, 0.004] | 1.00 | 0.95 / 0.86 / 0.75 | 0.98 | 46.4 | 1.000 | 1.00 | 0.68 | 0.674 | 0.826 | 0.868 | A1 A2 A7 |
| B0.4-A | A | 0.852 | [−0.002, 0.004] | 1.00 | 0.94 / 0.86 / 0.76 | 0.98 | 46.2 | 1.000 | 1.00 | 0.69 | = B0 | = B0 | 0.868 | A1 A2 A7 |
| B0.8-P | P | 0.814 | [−0.064, −0.009] | 0.182 | 0.91 / 0.84 / 0.71 | 0.97 | 30.9 | 0.991 | 1.00 | 0.43 | 0.668 | 0.321 | 0.863 | A1 A2 A7 |
| **B0.8-A** | A | **0.751 (0.743–0.765)** | **[−0.160, −0.057]** | **0.016** | 0.88 / 0.77 / 0.70 | 0.97 | 30.6 | 0.991 | 1.00 | 0.42 | = B0 | = B0 | 0.78–0.80 | **A1 A7** |
| D0.75-P | P | 0.857 | [−0.010, 0.023] | 1.00 | 0.95 / 0.86 / 0.74 | 0.97 | 33.9 | 0.999 | 1.00 | 0.45 | 0.672 | 0.835 | 0.861 | A1 A2 A7 |
| D0.5-P | P | 0.844 | [−0.031, 0.019] | 1.00 | 0.96 / 0.85 / 0.72 | 0.97 | 29.8 | 0.998 | 1.00 | 0.41 | 0.666 | 0.960 | 0.859 | A1 A2 A7 |
| **D0.33-P** | P | **0.761** | **[−0.136, −0.046]** | **0.016** | 0.92 / 0.79 / 0.71 | 0.96 | 26.5 | 0.985 | 1.00 | 0.35 | 0.670 | 0.952 | 0.775 | **A1 A7** |
| CJ0.1-A | A | 0.851 | [−0.002, 0.002] | 1.00 | 0.94 / 0.85 / 0.76 | 0.98 | 29.5 | 0.998 | 1.00 | 0.57 | = B0 | = B0 | 0.865 | A1 A2 A7 |
| CJ0.2-A | A | 0.851 | [−0.004, 0.004] | 1.00 | 0.94 / 0.85 / 0.77 | 0.97 | 24.1 | 0.995 | 1.00 | 0.47 | = B0 | = B0 | 0.865 | A1 A2 A7 |
| CJ0.4-A | A | 0.849 | [−0.017, 0.004] | 1.00 | 0.95 / 0.86 / 0.76 | 0.95–0.97 | 18.2 | 0.982 | 0.96 | 0.38 | = B0 | = B0 | 0.863 | A1 A2 A7 |
| CN-P | P | 0.835 | [−0.042, 0.010] | 1.00 | 0.94 / 0.81 / 0.73 | 0.94 | 16.4 | 0.956 | 0.87 | 0.39 | 0.671 | 0.739 | 0.859 | A1 A2 A7 |
| Q50-70-P | P | 0.866 | [−0.003, 0.028] | 1.00 | 0.97 / 0.85 / 0.75 | 0.94–0.96 | 34.5 | 0.978 | 1.00 | 0.33 | 0.682 | 0.882 | 0.86 | A1 A2 A7 |
| Q50-70-A | A | 0.852 | [−0.009, 0.008] | 1.00 | 0.95 / 0.86 / 0.76 | 0.97 | 34.5 | 0.975 | 1.00 | 0.32 | = B0 | = B0 | 0.866 | A1 A2 A7 |
| Q30-50-P | P | 0.857 | [−0.011, 0.020] | 1.00 | 0.95 / 0.85 / 0.78 | 0.94–0.95 | 32.0 | 0.957 | 1.00 | 0.31 | 0.676 | 0.998 | 0.83–0.85 | A1 A2 A7 |
| Q30-50-A | A | 0.850 | [−0.016, 0.010] | 1.00 | 0.95 / 0.86 / 0.74 | 0.97–0.98 | 32.1 | 0.958 | 1.00 | 0.31 | = B0 | = B0 | 0.861 | A1 A2 A7 |
| **K1-P** (D0.5 + NF4) | P | **0.802** | **[−0.082, −0.017]** | **0.016** | 0.95 / 0.84 / 0.70 | 0.95–0.96 | 29.5 | 0.990 | 1.00 | 0.35 | 0.677 | 0.269 | 0.812 | **A1 A7** |
| K2-P (D0.5 + CN + NF4) | P | 0.835 | [−0.054, 0.023] | 1.00 | 0.97 / 0.81 / **0.61** | **0.91** | 16.2 | **0.932** | 0.87 | 0.32 | 0.670 | 0.238 | 0.810 | A1 A2 **A4 A5** A7 |
| K3-PA (NF4; CJ0.2) | P+A | 0.833 (0.828–0.839) | [−0.044, −0.002] | 1.00 | 0.93 / 0.87 / 0.73 | 0.95 | 26.6 | 0.991 | 1.00 | 0.12 | 0.687 | 0.077 | 0.84–0.85 | A1 A2 A7 |
| K4-A (CJ0.2, B0.4, N2) | A | 0.851 | [−0.008, 0.004] | 1.00 | 0.95 / 0.85 / 0.76 | 0.97 | 26.5 | 0.993 | 1.00 | 0.33 | = B0 | = B0 | 0.86 | A1 A2 A7 |

For stochastic arms, the CI and per-generator values shown are from one seed (all seeds are in `results_table.txt`).

**Failure counts over the 31 arms:**
| Criterion | Arms failing |
|---|---|
| A1 (gate) | 31 |
| A7 (per generator) | 31 |
| A2 (significant reduction after Holm) | 28 |
| A4 (semantics) | 1 (K2-P) |
| A5 (probe-C) | 1 (K2-P) |
| A6 (deployable) | 0 |
| A8 (local-edit evidence) | 0 |

## 3. Five best treatments (lowest mean probe-10 AUC)
| # | Arm | Mean AUC (seeds) | 95% CI (one seed) | ΔAUC vs B0 | Holm p | What failed |
|---|---|---|---|---|---|---|
| 1 | **B0.8-A**: blur σ 0.8, training only (p 0.5) | **0.751** (0.743–0.765) | [0.687, 0.796] | [−0.160, −0.057] | **0.016** | A1, A7 (SDXL 0.88, lower bound 0.81) |
| 2 | **D0.33-P**: tile downscaled to a third (about 170 px) | **0.761** | [0.708, 0.814] | [−0.136, −0.046] | **0.016** | A1, A7 (SDXL 0.92) |
| 3 | **K1-P**: downscale 0.5 + noise floor 4 | **0.802** (0.801–0.803) | [0.751, 0.850] | [−0.082, −0.017] | **0.016** | A1, A7 (SDXL 0.95) |
| 4 | B0.8-P: blur σ 0.8, train + inference | 0.814 | [0.769, 0.860] | [−0.064, −0.009] | 0.18 | A1, A2, A7 |
| 5 | N8-A: noise σ 8, training only | 0.821 (0.818–0.825) | [0.771, 0.863] | [−0.058, −0.009] | 0.22 | A1, A2, A7 |

* **Significance:** only three arms show a reduction that survives Holm (p 0.016 each).
* **CIs:** none of them comes within its CI of 0.65; the lowest upper bound is 0.796.
* **Probe-R** also stays high (0.775–0.81). So even where probe-10 fell, the cue is still present in the richer residual and spectrum statistics.

## 4. A7: hard criterion
* **A7 is a hard criterion** in the approved, implemented version: `candidate = all(A1, A2, A4, A5, A6, A7, A8)` (`mitigation.criteria`; `config.json` → `criteria_selection_S.A7`).
* In design v1, A7 was "reported, not pass/fail". Your correction 3 made it a hard rule (each generator's 95% CI lower bound ≤ 0.65), and v2 implemented exactly that.
* **It did not decide the outcome:** every arm already fails A1. A7 adds that **SDXL is significantly above the gate under every treatment**.

## 5. Preservation measurements
**Probe-C (CLIP linear probe):**
* B0 **0.978 [0.963, 0.991]**; all arms 0.91–0.98. Only K2-P fell below B0 − 0.05.
* High-level "generated vs real" information survives every treatment, and is far stronger than the 10 trivial statistics.
* Fitted on S and scored on validation: 0.945. On FLUX: **0.932** (exploratory).

**Local-edit evidence (LEP)** (120 AI-edited + 40 non-AI TGIF training images):
* B0: AI **0.677 [0.644, 0.718]** (small regions 0.708); non-AI 0.705 (small 0.787).
* Across all treatments with a P part, the AI-edit score is 0.666–0.688. The largest drop is 0.011, so A8 passed everywhere.
* **Caveat:** the patch probe is weak at baseline (0.68), so A8 had little power to detect damage.

**ELA-map correlation** with the untreated tile:
* B0.4 0.68; blur and downscale 0.35–0.45; colour 0.38–0.57; JPEG 0.31–0.33.
* **Noise-type arms 0.02–0.27** (N4/N8/NF4/NF6/K3 ≤ 0.13): ELA evidence is essentially **destroyed** by added noise.

**Patch noise inconsistency** (edited vs clean region):
* B0 0.938. Noise and noise-floor arms collapse it to 0.04–0.45.
* Blur, downscale and JPEG keep it (0.32–1.0).
* So noise treatments erase exactly the splice and inpainting noise evidence forensics relies on.

**pHash (63-bit):**
* Median distance 0 for every arm. The share ≤ 4 bits is 1.00, except CN-P and K2-P (0.87, median 2) and CJ0.4-A (0.96).
* Ownership-style hashing is robust to all but strong colour normalisation.

**Semantics:**
* CLIP cosine ≥ 0.956 for every arm except K2-P (0.932). Caption change |Δ| ≤ 0.005.
* A4 failed only for K2-P.

## 6. Validation and FLUX (B0 only; no candidate existed)
* **Validation (28 pairs), B0:**
  * probe-10 fitted on S, scored on C: **0.827 [0.736, 0.917]**;
  * probe-R: 0.892;
  * probe-C: 0.945.
  * The shortcut generalises from the training split to validation.
* **FLUX (exploratory, never used in any rule):**
  * within FLUX: 0.673 [0.580, 0.765];
  * probe-10 fitted on S, scored on FLUX: 0.705;
  * probe-R: 0.727;
  * **probe-C 0.932 [0.886, 0.971]**.
  * The trivial cue transfers only partly to an unseen generator, while the CLIP-level signal transfers strongly.

## 7. Does the evidence support "smoothness shortcuts cannot be sufficiently reduced with the tested treatments"?
**Yes, within the tested family, with stated limits.**

**Why:**
1. **No arm, strength or seed reaches 0.65.** The lowest point estimate is 0.743 (one seed of B0.8-A). The best CI upper bound is 0.796.
2. **Dose-response:**

   | Treatment | AUC by strength |
   |---|---|
   | Blur (training-only) | σ 0.4: 0.852 → σ 0.8: 0.751 |
   | Downscale | ×0.75: 0.857 → ×0.5: 0.844 → ×0.33: 0.761 |
   | Noise floor | 2: 0.850 → 4: 0.841 → 6: 0.827 |

   Reaching 0.65 would need blur σ ≥ 1.0, which is a reserved held-out robustness condition, or tiles below about 170 px. Both remove the high-frequency content a forensic detector needs.
3. **The cue is shared and generator-dependent.** Without the smoothness features {hf_ratio, sharpness}, the probe falls from 0.851 to **0.599**; without the colour features, only to 0.837. SDXL stays ≥ 0.88 everywhere.
4. **Noise-type mitigation destroys forensic evidence** (ELA, noise inconsistency) while moving the AUC by less than 0.03.
5. **The independent probe-R confirms it:** no arm goes below 0.775.

**Limits:**
* Linear probes on hand-made features are not a trained detector.
* 119 pairs (CI about ±0.04 pooled, ±0.06–0.1 per generator).
* Only class-independent pixel processing was tested. Learned invariance, data redesign and aligned pairs were not.
* Training-time blur did reduce the probe's reliance on the cue (0.751). That suggests training strategy, not preprocessing, is the more promising lever.
* The local-edit probe was weak.
* This is a pilot: decision-grade conclusions need non-pilot data.

## 8. Alternative research directions
**Labels:**
* **Established** = published method with peer-reviewed evidence in AI-image detection or ML.
* **Proposed** = our experimental adaptation.

Citations were checked online on 2026-11-25 (links at the end). Results quoted from papers are the authors' own claims.

### 8.1 Aligned authentic/AI pairs by reconstruction (established 2024–2025): **RECOMMENDED**
* **Motivation:** our F2 pairs share a caption, not the pixels. The detector can therefore use any global property of generated content (smoothness, colour style). If the AI image is instead a **reconstruction of the same real photo**, through the generator's autoencoder or a self-conditioned regeneration, content, layout and most image statistics match. The only remaining difference is the generative trace.
* **Literature:**
  * Rajan, Ojha et al., *Aligned Datasets Improve Detection of Latent Diffusion-Generated Images*, ICLR 2025. Reals vs their LDM-autoencoder reconstructions, with no denoising. The authors report generalisation to later SD versions, Playground, Kandinsky, PixArt-α, LCM and Midjourney, and less reliance on spurious correlations.
  * Guillaro et al., *A Bias-Free Training Paradigm for More General AI-generated Image Detection* (B-Free), CVPR 2025. Self-conditioned reconstructions and inpainted variants keep real and fake semantically aligned.
  * Chen et al., *DRCT*, ICML 2024. Diffusion reconstructions of real images serve as hard samples.
* **Our evidence:**
  * Run 3 already produced VAE round trips of every source photo. They are **not** separable from the originals by the gate probe: H3 VAE controls 0.48–0.58 for all three training generators.
  * So an aligned VAE pair **already passes the 0.65 gate** on pilot data, where F2 fails at 0.835.
* **Implementation:** reals → VAE encode/decode (SDXL VAE, also used by PixArt; SD3.5's 16-channel VAE; FLUX's VAE for evaluation only). Optionally, B-Free-style partial regeneration later.
* **Advantages:**
  * Removes content and smoothness confounding by construction.
  * Cheap: no denoising loop.
  * Fits AAWF directly: "is this image a generative re-rendering of a known reference?"
* **Disadvantages:**
  * The detector may learn one **decoder fingerprint**. It needs several VAEs, plus testing on fully generated F2 and FLUX.
  * Does not directly cover fully generated scenes; F2 stays as the evaluation set.
* **Data:** existing sources (4,800 selected photos) → reconstructions. Fully generated F2 is needed only for evaluation, not at full training scale.
* **Cost:**
  * Pilot: **none new**; the 233 pilot VAE controls exist.
  * Full: about 4,800 × 3 VAEs on a T4, roughly 1 h, against about 18 h of F2 generation.
  * Drive: about 1.5–3 GB (E1 JPEG + PNG).
* **New-shortcut risk:** decoder-specific artefacts; and VAE reconstructions are near-lossless, so the task is hard and may need high-resolution input. Check against the gate, probe-R, the held-out robustness conditions and cross-VAE transfer.
* **AAWF compatibility: high.**
  * The reference-aware indicator compares a query with a registered reference; aligned pairs are exactly reference vs AI re-rendering.
  * Ownership verification (pHash, watermark) is untouched.
* **Pilot (CPU-only, existing data):** see §9.

### 8.2 Covariate-balanced sampling on smoothness, sharpness and HF energy (established statistics; proposed here)
* **Motivation:** make the nuisance statistic carry no label information by matching its distribution across classes, as in stratification or matching under covariate shift (Shimodaira 2000).
* **Implementation:** per stratum of hf_ratio and sharpness, sample equal numbers of real and AI images, or reweight by inverse class frequency per stratum.
* **Advantages:** simple; no new images if the pool is large enough.
* **Disadvantages:**
  * **Circular on the gate:** matching on the probe's own features drives probe-10 towards 0.5 by construction, so validation must use probe-R and held-out features.
  * Selects atypical images: smooth real photos are often defocused, low-light or downscaled. That creates a **new selection shortcut**.
  * Large data loss: F2 and real overlap little (hf_ratio medians 0.16–0.22 vs 0.28).
* **Data:** a large pool, so it needs the full selection or more sources.
* **Cost:** CPU only.
* **Risk:** high (selection bias).
* **Compatibility:** neutral.
* **Pilot:** CPU, on pilot data. Stratify, then measure probe-R and probe-C AUC and the per-generator results, plus how much data survives.

### 8.3 Alternative source photos and generation strategies (proposed; GPU)
**Options:**
* **(a)** Higher-resolution camera originals downsampled with one documented pipeline, for both classes. For example, real photos at their native resolution with a generation scale that matches.
* **(b)** Low-strength img2img or partial regeneration. This is closer to B-Free; edited, not fully generated.
* **(c)** A diverse real pool that includes legitimately smooth photos (denoised smartphone, night mode).

**Assessment:**
* **Literature:** Grommelt et al., *Fake or JPEG?* (ECCV 2024 Workshops), showed that JPEG and size biases in GenImage drive detectors, and that removing them raised cross-generator performance by more than 11 points. Dataset construction matters as much as models.
* **Advantages:** attacks the cause.
* **Disadvantages:** needs new generation (GPU), so it is CP2-scale work. Smoothness is partly **intrinsic** to diffusion outputs, so this may not remove it.
* **Cost:** GPU hours comparable to F2.
* **Risk:** medium (new processing traces); every step needs the gate and metadata checks.
* **Compatibility:** good.
* **Pilot:** 60–120 images on a T4 after approval. Not recommended before 8.1's CPU pilot.

### 8.4 Shortcut-resistant representations: frozen foundation features (established)
* **Literature:**
  * Ojha et al., *Towards Universal Fake Image Detectors…* (UnivFD), CVPR 2023: linear probe on CLIP ViT-L/14.
  * Cozzolino et al., *Raising the Bar of AI-generated Image Detection with CLIP*, CVPR 2024 Workshops: few-shot CLIP detector, better out-of-distribution and laundered-image robustness.
  * B-Free uses DINOv2.
* **Our evidence:** probe-C is 0.978 in-split, **0.932 on unseen FLUX**, and robust to every treatment (≥ 0.91).
* **Advantages:** strong transfer; cheap linear heads (CPU).
* **Disadvantages:**
  * On non-aligned data, CLIP may detect **content and style** differences of generated scenes, a semantic shortcut. It must be combined with aligned pairs (8.1) to be interpretable.
  * Weaker for small local edits.
* **Cost:** CPU feasible (frozen features); ViT-L/14 is slower than B/32.
* **Compatibility:** good as the global AI-indicator branch; localisation needs a separate branch.
* **Pilot:** part of §9.

### 8.5 Domain generalisation and invariant representation learning (established in ML; experimental here)
* **Literature:**
  * Geirhos et al., *Shortcut learning in deep neural networks*, Nature Machine Intelligence 2020;
  * IRM (Arjovsky et al. 2019);
  * Group DRO (Sagawa et al., ICLR 2020);
  * DANN (Ganin et al., JMLR 2016);
  * adversarial removal of a known bias (Kim et al., *Learning Not to Learn*, CVPR 2019).
* **Implementation:** treat generators or smoothness strata as environments or groups; add an adversary that predicts hf_ratio from the embedding.
* **Advantages:** targets the known nuisance directly.
* **Disadvantages:** needs model training (Phase-3-like) and GPU. IRM is known to be fragile in practice. Results are hard to validate with small data.
* **Cost:** GPU hours per run.
* **Risk:** medium.
* **Compatibility:** good.
* **Pilot:** only after Phase 3 approval; a linear version on frozen features is possible on CPU.

### 8.6 Training strategies against shortcut dependence (established)
* **Literature:**
  * Wang et al., *CNN-generated images are surprisingly easy to spot… for now*, CVPR 2020: blur and JPEG augmentation improves generalisation.
  * JTT, *Just Train Twice* (Liu et al., ICML 2021), and LfF (Nam et al., NeurIPS 2020): up-weight the examples a shortcut gets wrong.
* **Our evidence:** training-time blur σ 0.8 gave the largest reduction (0.751), scored on **untreated** images.
* **Conflict:** stronger blur (≥ 1.0) is reserved for held-out robustness tests. Using it would need your decision to redefine those test conditions.
* **Advantages:** inference unchanged; established.
* **Disadvantages:** reduces reliance, does not remove the data separability. The gate (a dataset property) stays failed.
* **Cost:** training (GPU).
* **Compatibility:** good.
* **Pilot:** frozen-feature linear version on CPU, then a small GPU run after approval.

### 8.7 Is the current gate appropriate for the final AI-indicator objective? (your decision)
* **What the gate does well:** it was designed to catch **processing shortcuts** (size, aspect, format, JPEG, source pipeline). On those, F2 now **passes cleanly**: size and format AUC 0.50, JPEG tables 100% matched, JPEG grid 0.57.
* **What it now measures:** what remains is a property of **generated pixels**: lower high-frequency energy and sharpness, consistent with published spectral analyses of diffusion images.
* **The tension:** for a fully generated image, requiring that a 10-statistic probe cannot separate it from its source asks the dataset to hide a real (if fragile) generation trait. That trait is still dangerous as the *only* cue a detector learns, because it is defeated by denoising, upscaling or added grain.
* **Options** (no threshold change proposed):
  1. Keep the gate unchanged and apply it to **aligned reconstruction pairs** (8.1). They already pass on pilot data.
  2. Keep the gate as a **dataset-processing** gate (metadata, size, format, JPEG). Add a separate, pre-registered **robustness requirement** for detectors on the reserved held-out conditions (blur ≥ 1, resizing, noise, social chains), so that reliance on smoothness is caught at evaluation.
  3. Leave everything as is. Fully generated F2 then cannot pass, and CP2 for F2-based training stays blocked.

  Each changes the role of the gate, so it is a formal decision (proposed R3-D9 / R3-D10), not something I can assume.

## 9. Recommended next step (undergraduate scope): CPU-only aligned-pair pilot, no new images
**Proposal R3-D9** (not implemented; for your review):
* **Data:** existing pilot only.
  * Training split: real sources vs their **VAE round trips** (SDXL and SD3.5 VAEs; PixArt shares the SDXL-type VAE). Test candidates stay untouched.
  * Evaluation: (i) the same contrast on validation; (ii) **fully generated F2** vs source on validation; (iii) FLUX (F2 and FLUX-VAE pairs), exploratory.
* **Measurements:**
  * the 0.65 gate and probe-R on aligned pairs;
  * frozen-feature linear probes (CLIP B/32; DINOv2-small, cached on the laptop) **trained on aligned pairs, tested on fully generated F2 and FLUX** (cross-contrast transfer);
  * sensitivity to the reserved held-out conditions, as evaluation only;
  * per generator / VAE.
* **Questions:**
  1. Do aligned pairs pass the gate and probe-R?
  2. Does a detector trained without the smoothness cue still detect fully generated and unseen-generator images?
* **Cost:** CPU about 1–2 h (Colab CPU or laptop); no GPU; no generation; Drive < 100 MB.
* **Decision value:** if transfer is good, CP2 could be re-scoped to cheap VAE reconstructions for training (about 1 h of T4) plus a smaller F2 evaluation set, instead of about 18 h of F2 generation.
* **Pre-registration:** the same rules as R3-D8: a frozen config, a lock before validation and FLUX, Holm correction, no use of test candidates.

## 10. Limitations of this report
* **Pilot scale:** 119 / 28 / 55 pairs.
* **Probes:** linear probes only, not a trained detector.
* **A8:** low power (weak local-edit baseline). ELA and noise-inconsistency damage were reported but had no criterion.
* **Unfinished paths:** the B0-only validation and FLUX paths were exercised, but the confirmation path with a locked arm was tested on the laptop only.
* **Literature:** summaries reflect the papers' own claims. Relevance to our data is a hypothesis until a pilot.

## Sources
* [Rajan et al., ICLR 2025 (arXiv 2410.11835)](https://arxiv.org/abs/2410.11835)
* [Guillaro et al., B-Free, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Guillaro_A_Bias-Free_Training_Paradigm_for_More_General_AI-generated_Image_Detection_CVPR_2025_paper.pdf)
* [Grommelt et al., Fake or JPEG? (arXiv 2403.17608)](https://arxiv.org/abs/2403.17608)
* [Chen et al., DRCT, ICML 2024](https://proceedings.mlr.press/v235/chen24ay.html)
* [Cozzolino et al., CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/WMF/html/Cozzolino_Raising_the_Bar_of_AI-generated_Image_Detection_with_CLIP_CVPRW_2024_paper.html)
* Not re-checked online (standard references): Ojha et al. CVPR 2023; Wang et al. CVPR 2020; Geirhos et al. NMI 2020; Arjovsky et al. 2019; Sagawa et al. ICLR 2020; Ganin et al. JMLR 2016; Kim et al. CVPR 2019; Liu et al. ICML 2021; Nam et al. NeurIPS 2020; Shimodaira 2000.
