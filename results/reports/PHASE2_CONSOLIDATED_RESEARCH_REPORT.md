# Phase 2 global AI-image detection: consolidated research report (R3-D8 → R3-D10-b v2)

**Version 1, 2026-11-29.** This report consolidates six pre-registered, frozen and independently validated experiments.

* **Accepted frozen verdicts (unchanged, not reinterpreted):**

  | Experiment | Frozen verdict |
  |---|---|
  | R3-D8 | closed, NEGATIVE (no treatment met A1–A8) |
  | R3-D9 | NOT SUPPORTED (failed C2, C3, C4, C5) |
  | AAWF-F1 | NOT SUPPORTED |
  | R3-D10-a | TRACE NOT SUPPORTED (DEGRADATION-SENSITIVE, INCONCLUSIVE CONTROL) |
  | **AAWF-F2** | **NOT FEASIBLE** |
  | **R3-D10-b v2** | **NOT SUPPORTED** |

* **Status:**
  * All results are **exploratory**, on development data.
  * CP2 is **not approved**; Phase 3 is **not approved**; the F2 dataset shortcut gate stays at **0.65**.
  * No Tier B images exist. The 28 test candidates are untouched. No blockchain work.
* **Sources:** this report adds no new experiment and recomputes nothing. Every number is taken from the six validation reports and review records listed in §9.

---

## 0. Executive summary

1. **Research question.** Can a *global* AI-image detector built on frozen foundation features (CLIP, DINOv2) or on training-free forensic signals
   keep its false-positive rate under control when authentic photos are degraded (blur, JPEG, resizing, noise)?
2. **Implementation: fully successful.**
   * Six experiments were designed, packaged, run on Colab, frozen before any validation data were touched, imported read-only and reproduced with independent code.
   * There were 0 unexplained mismatches, and no verdict was ever retuned.
3. **Scientific hypotheses: none supported by its own pre-registered robustness criteria.**
4. **The strongest positive findings (exploratory, descriptive):**
   * CLIP + DINOv2 fusion separates clean AI from authentic images at AUC about 0.95 on development photos (0.89 validation, 0.90 FLUX).
   * Robust per-condition thresholds roughly halve the worst-condition false-positive rate (0.216 → 0.123).
   * DINOv2 is the most condition-stable detector in every experiment.
5. **One common failure mechanism links almost every negative result: smoothness entanglement.**
   * The generated (F2) images are systematically smoother than their own source photos (dataset gate 0.8345 against 0.65).
   * Detectors trained or calibrated on this contrast partly learn "less fine detail = AI".
   * Blur and down-scaling then make authentic photos look AI-like, in every detector family tested (semantic, low-level, reconstruction, fusion).
6. **Readiness.** The framework is not ready for confirmatory independent evaluation.
7. **Recommended next steps (design only, awaiting approval):**
   * AAWF-F3, degradation-aware training of the CLIP/DINOv2 heads on stored features (`docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`);
   * a staged smoothness-matched dataset pilot (`docs/SHORTCUT_SMOOTHNESS_MATCHED_PILOT_PROPOSAL.md`).

---

## 1. Motivation and research programme

**Starting point.**
* The AAWF framework needs a global AI-image detector whose false positives on authentic photos remain controlled after ordinary processing.
* The Phase 2 data audit showed that the generated images (F2: SDXL, PixArt-Σ, SD3.5-medium, generated from COCO captions at the source photo's size and saved with the source photo's JPEG tables) still differ from their own source photos in simple image statistics.
  * The **shortcut probe** (10 statistics, logistic regression, photo-grouped 5-fold; `docs/SHORTCUT_PROBE_METHOD.md`) separates them at **0.8345 [0.797, 0.871]**, against the approved gate of **0.65**.
  * The probe is driven by `hf_ratio` and sharpness.

**Programme logic.** Each experiment was designed after the previous one's validation:

| # | Experiment | Motivation (from the previous result) | Hypothesis family |
|---|---|---|---|
| 1 | **R3-D8** shortcut mitigation (CPU) | Gate fails at 0.83 | class-independent processing can bring the probe to ≤ 0.65 without destroying forensic evidence |
| 2 | **R3-D9** aligned-pair pilot (CPU) | Shortcut cannot be processed away; reconstruction pairs remove content differences | a decoder (VAE) trace learned from aligned real-vs-VAE pairs is visible to frozen features and transfers to F2 |
| 3 | **AAWF-F1** adaptive fusion (CPU) | Single detectors are blur-sensitive (CLIP) or weak (DINOv2, aligned CLIP) | condition-adaptive fusion of three detectors beats the best single detector, robustly |
| 4 | **R3-D10-a** low-level trace (CPU) | Frozen semantic features barely see the VAE trace (R3-D9) | a low-level residual trace exists, is decoder-general and survives processing |
| 5 | **AAWF-F2** robustness-constrained fusion (CPU) | F1's fusion gained AUC but kept blur false positives | robustness-constrained thresholds/weights make fusion robust; adaptive weights add to fixed |
| 6 | **R3-D10-b v2** reconstruction distance (T4) | R3-D10-a trace is JPEG-fragile, so a native-resolution known-decoder test came next | a training-free AEROBLADE-style distance detects AI robustly and complements CLIP/DINOv2 |

---

## 2. Shared datasets, features and protocol

### 2.1 Data (identical across experiments unless stated)

| Set | Content | Role |
|---|---|---|
| **S** | 119 training-split COCO photos with their F2 counterparts (SDXL 46, PixArt 39, SD3.5 34) | development: fitting, nested out-of-fold evaluation, criteria |
| **C** | 28 validation photos (SDXL 10, PixArt 9, SD3.5 9) | exploratory second look; frozen models only |
| **X** | 55 FLUX.1-schnell images and their photos (generator never used for training) | exploratory unseen-generator second look |
| **E** | TGIF SD2 inpainting: 40 full-regeneration (fr), 40 spliced (sp) | exploratory local-edit illustration |
| **Test candidates** | 28 frozen pairs | **never loaded** by any experiment; guarded in code; reserved for one confirmatory use |
| Reserved conditions | blur σ ≥ 1.0, WebP, social-media chains | refused in code by every package |

**Degradation conditions** (applied identically to both classes):

| Set | Conditions |
|---|---|
| **K_train** (10) | clean, blur 0.4, blur 0.8, jpeg 60, jpeg 80, down 0.5, down 0.75, up 1.5, noise σ 2, noise σ 4 |
| **K_unk** (8) | blur 0.6, jpeg 70, down 0.6, noise 3, blur 0.4 + jpeg 70, down 0.75 + jpeg 60, noise 2 + jpeg 80, blur 0.8 + down 0.75 |

* K_unk is "unseen" in parameter value and combination, not in degradation type.
* Truly new degradation types (the reserved ones) were never evaluated.

### 2.2 Features and detectors

| Component | Detail |
|---|---|
| Backbones | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, pinned commit `3d74acf9…`), 512-d; DINOv2-small (`facebook/dinov2-small`, pinned commit `ed25f3a3…`), 768-d stored vector |
| Views | Vg (512 tile) and Vn (native 224 crop), selected per detector by inner CV |
| Crop seeds | 0, 1, 2 (criteria required every seed unless stated) |
| Level-0 heads | StandardScaler + logistic regression (class-balanced), C ∈ {0.01, 0.1, 1, 10} |
| Detectors | D1 = CLIP-F2, D2 = DINOv2-F2, D3 = aligned CLIP (R3-D9 TV) |
| Training data of the heads | **clean images only** (F1 `fit_detector` uses `FEAT["clean"]`). Degradations entered only at the fusion, threshold or estimator level |

### 2.3 Protocol safeguards (all experiments)

* **Pre-registration:** every experiment followed a written design with exact acceptance criteria. A design version (v1) and the approved version are both preserved in `docs/`.
* **Write-once freeze:**
  * A freeze was written after the S analysis and before any C/X/E data were loaded, and the code refuses later stages without a verified freeze.
  * It holds the hashes of S results, models, thresholds and verdict.
* **Grouping:** source-photo-grouped nested cross-validation (5 outer × 4 inner); folds are assigned by a sha256 rule.
  * A photo, its F2 counterpart, every degradation and every crop seed always stay in the same fold.
* **Thresholds:** fitted only on out-of-fold training scores. R3-D10-b and F2 use the finite-sample rule τ = nextafter(s₍ₖ₊₁₎), k = ⌊αn⌋, with ties never flagged.
* **Statistics:**
  * photo bootstrap (B 2000, `default_rng(0)`);
  * Mann-Whitney AUC; Wilson intervals for rates;
  * Holm correction within each hypothesis family.
* **Review:**
  * outputs imported read-only and hashed before and after the review;
  * metrics recomputed with independent code;
  * earlier evidence re-hashed at every review.

---

## 3. Experiments

### 3.1 R3-D8: class-independent shortcut mitigation (closed, NEGATIVE)

* **Hypothesis.** Some class-independent processing (noise, blur, downscaling, JPEG, colour jitter, or combinations; 31 arms) brings the matched shortcut probe to ≤ 0.65 while preserving semantics and forensic evidence.
* **Design:**
  * S only, 119 pairs, 3 seeds;
  * probe-10 out-of-fold AUC against the paired baseline B0 = 0.8507;
  * paired bootstrap and Holm;
  * CLIP-cosine semantics guard; ELA and noise-inconsistency retention; local-edit evidence (A8).
* **Frozen criteria:**

  | Criterion | Requirement (every seed) |
  |---|---|
  | A1 | pooled probe ≤ 0.65 |
  | A2 | Holm-significant reduction vs B0 |
  | A4 | semantics |
  | A5 | probe-C |
  | A6 | deployable |
  | A7 | per-generator probe CI lower bound ≤ 0.65 |
  | A8 | local-edit evidence |

* **Results:**
  * No arm met A1–A8: all 31 failed A1 and A7, and 28 failed A2.
  * Best arm: training-time blur σ 0.8, **0.751** (Holm p 0.016), still above 0.65.
  * **SDXL stayed ≥ 0.88 under every treatment.**
  * Noise treatments destroyed ELA and noise-inconsistency evidence (ELA r down to 0.02) while barely moving the probe.
* **Implementation:** succeeded (82/82 arm-seed evaluations; AUCs recomputed with a 0.0000 difference).
* **Scientific:** negative. The smoothness difference is in the generated data. Processing that reduces it removes information first.
* **Errata (recorded, outcome unchanged):**
  * E1: the "non-AI" local-edit set was Firefly inpainting, which is AI.
  * E2: reserved generators were used in a diagnostic, a protocol deviation.

### 3.2 R3-D9: aligned real-vs-VAE pairs on frozen features (NOT SUPPORTED)

* **Hypothesis.** Training on aligned pairs (authentic A1 vs its own VAE reconstruction V, same JPEG history) gives a decoder trace that is visible to frozen CLIP/DINOv2 features, transfers to fully generated F2 images, is robust to blur and is decoder-independent.
* **Design:**
  * contrasts TF (A vs F), TV (A1 vs V), hybrids TFV and TFVm;
  * 2 backbones × 3 seeds, nested CV;
  * τ = 5% out-of-fold FPR;
  * C (28 photos) second look.
* **Frozen criteria (every seed):**

  | Criterion | Requirement | Result |
  |---|---|---|
  | C1 | aligned-pair shortcut probe ≤ 0.65 | **PASS** |
  | C2 | A1-vs-V AUC ≥ 0.75 | FAIL: 0.62–0.70 |
  | C3 | transfer to F2: AUC ≥ 0.75, TPR ≥ 0.40, FPR ≤ 0.10 | FAIL: TPR 0.11–0.54 |
  | C4 | blur FPR increase ≤ 0.10 | FAIL: 0.143 on 2 seeds |
  | C5 | leave-one-decoder-out ≥ 0.70 | FAIL: 0.58–0.67 |
  | C6 | JPEG history is not a confound | **PASS** |

* **Results:**
  * The trace is barely visible to frozen features.
  * Yet TV-CLIP transfers to F2 at AUC 0.82–0.90 with **0 false positives in 84 validation decisions**, and it greatly reduces the blur shortcut (FPR increase +4 to +14 points vs +54 to +64 for F2-only CLIP).
  * FLUX: F2-only CLIP 0.92 vs aligned CLIP 0.79.
  * TGIF spliced edits: 0.50–0.53.
* **Implementation:** succeeded (validation scores re-predicted to 1e-16).
* **Scientific:** not supported. The result is high specificity with low recall.

### 3.3 AAWF-F1: adaptive multi-detector fusion (NOT SUPPORTED)

* **Hypothesis.** Fusing D1–D3 with condition-adaptive weights (M6: softplus gating on an estimated degradation posterior q̂) beats the best single detector on AUC and worst-condition FPR, and beats fixed fusion (M5).
* **Design:**
  * K_train/K_unk, nested level-0/level-1;
  * pooled 5% threshold (OP1);
  * oracle (M8) and swap ablations;
  * estimator-leakage gate.
* **Frozen criteria (every seed):**

  | Criterion | Requirement | Result |
  |---|---|---|
  | A1 | ΔAUC vs BEST ≥ 0.02 | FAIL: +0.028 / +0.012 / +0.009 |
  | A2 | adaptive beats fixed | FAIL: ΔAUC ≤ 0.0035 |
  | A3 | wFPR ≤ 0.10 | FAIL: 0.10–0.30 |
  | A4 | TPR | **PASS** |
  | A5 | K_unk | FAIL |
  | A6 | calibration | FAIL: per-condition ECE up to 0.20 |
  | A7 | estimator leakage ≤ 0.70 | FAIL: leakage **0.832** |
  | A8 | selective accuracy | FAIL: 0.90–0.92 |

* **Results:**
  * HF3 (fusion > BEST) is Holm-significant (p 0.008), but below the pre-registered margin on 2 of 3 seeds.
  * Blur σ 0.8 FPR is about 21% (worst seed 30–33%). CLIP's authentic logits shift by +3 to +4.4 under smoothing.
* **Implementation:** succeeded (all metrics and CIs identical in independent recomputation).
* **Scientific:** not supported. The oracle was no better, so condition estimation was not the bottleneck in that architecture.

### 3.4 R3-D10-a: low-level residual trace (TRACE NOT SUPPORTED)

* **Hypothesis.** Hand-crafted residual, co-occurrence, NPR, spectrum and texture features (152-d) carry a decoder-general VAE trace that survives the JPEG view pipeline and degradations and is independent of smoothness.
* **Frozen criteria and results** (3 crop seeds):

  | Criterion | What it requires | Result |
  |---|---|---|
  | L1 | trace exists | **PASS**: M1 0.848–0.868 |
  | L2 | smoothness control | INCONCLUSIVE: kernel control 0.72–0.74 > 0.60 |
  | L3 | JPEG view | FAIL: 0.61–0.65 |
  | L4 | F2 transfer | FAIL: FPR 0.151 on one seed |
  | L5 | decoder generality | **PASS** |
  | L6 | degradations | FAIL: blur/down AUC 0.52–0.57, FPR +25 points |
  | L7 | permutation test | **PASS**: p 0.001 |
  | L8 | JPEG-grid diagnostic | **PASS** |

* **Implementation:** succeeded (M1 refit 0.8480 vs stored 0.8479).
* **Scientific:**
  * A strong, decoder-general trace exists at matched native history.
  * It is JPEG-, blur- and downscale-fragile.
  * Its independence from smoothness is **not established**.

### 3.5 AAWF-F2: robustness-constrained fusion (NOT FEASIBLE)

* **Hypotheses:**
  * robustness-constrained thresholds (ROB: per-condition finite-sample thresholds, maximum over K_train) and/or weights make fusion robust (P1, P2);
  * robust adaptive (RA) beats robust fixed (RF) (P3);
  * RF beats F1's operating point (P4) and the DINOv2 anchor (P5).
* **Design:**
  * 311 arms per seed, including threshold-only RT, RF, RA, Group-DRO, the DINOv2-anchored AN, the oracle OR, per-cell thresholds and conservative α 0.05;
  * condition estimator gated by leakage;
  * H1–H4 with Holm.
* **Frozen criteria (every seed):**

  | Criterion | What it requires | Result |
  |---|---|---|
  | P1 | wFPR ≤ 0.10, max increase ≤ 0.10, worst AUC ≥ 0.75, min TPR ≥ 0.50 | FAIL: met only in seed 1, by 5 arms |
  | P2 | robust on K_unk | FAIL: seed 0 |
  | P3 | adaptive beats fixed by ≥ 0.03 TPR | FAIL: +0.013 / −0.002 / +0.005 |
  | P4 | beats F1's operating point | FAIL: seed 1 |
  | P5 | beats the DINOv2 anchor | FAIL: seed 2, +0.030 |
  | P6 | estimator | FAIL: leakage 0.650 passes, accuracy 0.43 fails |
  | P7 | calibration | FAIL: max-condition ECE 0.11–0.15 |
  | P8 | uncertainty | FAIL: decision coverage 0.20–0.34 |

* **Results (S, mean of 3 seeds):**

  | Arm | AUC | TPR | wFPR | min-condition TPR |
  |---|---|---|---|---|
  | CLIP alone | 0.934 | 0.625 | 0.163 | 0.328 |
  | DINOv2 alone | 0.879 | 0.679 | **0.095** | 0.588 |
  | F1-M5 at OP1 | 0.948 | 0.795 | 0.216 | 0.557 |
  | threshold-only RT | 0.948 | 0.726 | 0.157 | 0.451 |
  | **RF** | 0.945 | 0.754 | **0.123** | 0.538 |
  | RA | 0.946 | 0.759 | 0.140 | 0.543 |
  | RF α 0.05 | 0.945 | 0.614 | 0.062 | 0.403 |

  * Blur 0.8 is the worst FPR condition and noise σ 4 the worst TPR condition, in every fused arm-seed.
  * H2 (RF < F1 wFPR): p 0.020, Holm 0.080, not significant.
  * Validation: RF wFPR 0.262. FLUX: AUC 0.905, wFPR 0.182. TGIF sp AUC 0.51.
* **Implementation:** succeeded (75,346 S values per seed and the C/X frozen-inference replay: 0 mismatches).
* **Scientific:** not feasible within the tested methods. Causes: a genuine smoothing/noise trade-off, seed instability of the robust threshold, and a strict criterion (§5.2).

### 3.6 R3-D10-b v2: AEROBLADE-style reconstruction distance (NOT SUPPORTED)

* **Hypothesis.** The LPIPS reconstruction distance through other generators' autoencoders is a training-free detector.
  * It is small for AI images and larger for authentic photos.
  * It is robust to equal-strength degradations, generalises to an unseen generator and complements CLIP/DINOv2.
* **Design:**
  * s_cross = bank without the image's own generator VAE; s_deploy = full bank; the FLUX VAE is held out;
  * grouped 5-fold sha256 cross-fit thresholds;
  * erratum E1, approved before execution, moved the primary operating point from α 0.10 to **α 0.05**, with 0.10 kept as a diagnostic.
* **Frozen criteria and results:**

  | Criterion | Requirement | Result |
  |---|---|---|
  | **B1** clean, PixArt + SD3.5 (73 photos) | AUC ≥ 0.75, CI low ≥ 0.65, TPR ≥ 0.40, FPR ≤ 0.10 | **PASS**: AUC 0.812 [0.755, 0.871], TPR 44/73, FPR **5/73 = 0.068** [0.030, 0.151] |
  | B1 at the α 0.10 diagnostic | same | would **FAIL**: FPR 8/73 = 0.110 |
  | **B2** blur | FPR increase ≤ 0.10 | **FAIL** at σ 0.8: FPR **33/73 = 0.452** (+0.384) |
  | **B3** JPEG/resize | FPR increase ≤ 0.10 | **FAIL**: down 0.5 30/73, down 0.75 20/73. JPEG 60 passes (+0.096) |
  | B4 FLUX | AUC ≥ 0.70 | pass: 0.875 (FPR 10/55) |
  | B5 independence from CLIP/DINOv2 | Spearman ≤ 0.5 | pass |
  | Q1–Q4 | AUC > 0.5 | all Holm-significant (p 0.002) |

  * **Decoder matrix:**
    * the 16-channel SD3.5 VAE separates every generator (0.968–0.982);
    * the 4-channel VAEs miss SD3.5 images (0.79); SD3.5 TPR is 5/34.
  * **Complementarity:** none. CLIP + DINOv2 0.9474 → 0.9474.
  * **Validation:** clean FPR 3/18.
* **Implementation:** succeeded (real decoder and LPIPS checks all_ok, PSNR 24.7–30.1 dB; all S/C/X values and thresholds reproduced bit-exactly). One design stage was not implemented (§5.1).
* **Scientific:** not supported. The distance measures fine-detail content, so degraded authentic photos become "easy to reconstruct".

---

## 4. Synthesis

### 4.1 Implementation success vs scientific hypothesis support

| Experiment | Implementation (pipeline, freeze, reproduction) | Primary scientific hypothesis | What the result licenses |
|---|---|---|---|
| R3-D8 | **success** | **not supported** | "class-independent processing in the tested grid does not reach the gate" |
| R3-D9 | **success** | **not supported** | "frozen features see little VAE trace; aligned training gives high-specificity, low-recall transfer" |
| AAWF-F1 | **success** | **not supported** | "fusion improves clean AUC (below the margin); adaptivity unsupported in that architecture" |
| R3-D10-a | **success** | **not supported** | "a native low-level trace exists but is fragile, and smoothness independence is unknown" |
| AAWF-F2 | **success** | **not feasible** | "robust thresholds reduce wFPR descriptively; no arm meets P1 in every seed" |
| R3-D10-b v2 | **success, except design item E11's TGIF part was not implemented** | **not supported** | "clean-condition reconstruction separation, not robust, no added value" |

**Implementation success is not evidence for any detection claim.** It shows only that the verdicts are trustworthy descriptions of what was tested.

### 4.2 Common failure mechanisms

| Mechanism | Where observed | Evidence |
|---|---|---|
| **M1. Smoothness entanglement.** AI images are smoother, so detectors learn "less detail = AI" | all six | gate 0.8345 (hf_ratio, sharpness); R3-D8 best only 0.751; blur/downscale false positives in CLIP (F1, F2), the residual trace (R3-D10-a) and the reconstruction distance (R3-D10-b); smoothness Spearman 0.39–0.55 for s_cross |
| **M2. Two-sided degradation trade-off.** Smoothing raises authentic scores and strong noise hides AI evidence, so one threshold cannot serve both | F1, F2 | blur 0.8 is the worst FPR condition and noise 4 the worst TPR condition in every fused arm-seed |
| **M3. Leak-accuracy conflict** for condition estimation | F1, F2 | estimator leakage 0.832 (F1); accurate estimators leak 0.63–0.88 and leak-free ones reach only 0.43 accuracy (F2) |
| **M4. Fragile low-level evidence** | R3-D9, R3-D10-a, R3-D10-b | trace removed by JPEG re-encoding, blur and down-scaling; frozen semantic features see little of it |
| **M5. Decoder asymmetry** | R3-D9 C5, R3-D10-b | 16-channel and 4-channel VAE families do not transfer symmetrically |
| **M6. Threshold transfer.** Operating points fitted on 119 photos overshoot on new photos | F2, R3-D10-b | validation wFPR 0.26 (F2); validation clean FPR 3/18 and FLUX 10/55 (R3-D10-b) |
| **M7. Small samples and strict worst-of-k criteria** | F2 (and F1) | worst-of-10 FPR rules at α 0.10 have low power even for an ideal detector (§5.2) |

**DINOv2 is the exception to M1:** its FPR is flat at about 0.08 in every condition, but it is the weakest separator (AUC 0.88).

### 4.3 Supported and unsupported conclusions

**Supported** (exploratory, development data):

| Conclusion | Strength |
|---|---|
| CLIP + DINOv2 fusion separates clean AI from authentic better than either alone (AUC 0.945–0.950 vs 0.934 / 0.879) | moderate |
| Robust per-condition thresholds lower the worst-condition FPR compared with F1's pooled operating point (0.216 → 0.123) | weak: H2 not significant after Holm |
| DINOv2 features are the most condition-stable | moderate |
| AI images are separable from authentic ones above chance by reconstruction distance under every tested degradation | strong, for "AUC > 0.5" only |
| A native-history low-level VAE trace exists and is decoder-general | moderate; smoothness independence not established |
| JPEG history is not the cause of the aligned-pair result (R3-D9 C6) | moderate |

**Not supported, or not established:**

| Claim | Status |
|---|---|
| Any detector or fusion with controlled FPR (≤ 0.10) under blur σ 0.8 and down ×0.5 in every seed | not supported |
| Condition-adaptive weighting improves on fixed weighting | not supported. This is failure to show superiority, **not** equivalence |
| Class-independent processing can remove the dataset shortcut | not supported in the tested grid |
| Frozen features can carry a transferable VAE trace with useful recall | not supported |
| Reconstruction distance adds information to CLIP + DINOv2 | not supported |
| The clean-condition separation reflects generator evidence rather than smoothness | **unresolved**: the central open question |
| Local / partial edit detection | not supported for global methods (TGIF sp at chance). Reconstruction-based local maps were never evaluated (§5.1) |
| Calibration or uncertainty fit for deployment | not supported (F1 A6/A8, F2 P7/P8) |

---

## 5. Required special documentation

### 5.1 R3-D10-b design item E11, TGIF part: NOT IMPLEMENTED / NOT EVALUATED

* **What E11 specified** (design table, `docs/PHASE2_R3D10B_AEROBLADE_DESIGN.md` §5): "C (28) second look; TGIF sd2 patch maps inside vs outside the mask", exploratory, no acceptance criterion.
* **What happened:**
  * The **C second-look part ran**: validation clean FPR 3/18.
  * The **TGIF patch-map part was never implemented**, in v1 or v2. The package contains no code for it and the run produced no E output.
  * This was my omission. The v1 and v2 delivery reports did not disclose it. It was found during the 2026-11-29 validation and is disclosed in `reports/PHASE2_R3D10B_VALIDATION.md` (item 10).
* **Status: NOT IMPLEMENTED / NOT EVALUATED.**
  * No local-map or partial-edit claim of any kind can be made for reconstruction distance.
  * Silence must not be read as a null result.
* **Why it does not change the frozen verdict:**
  1. E11 was **exploratory with no acceptance criterion** ("—" in the criteria column). The verdict rule uses only B1–B5 (with Q1–Q4 as Holm-tested support).
  2. The verdict is fixed by **B2 and B3 failing** (blur 0.8 FPR 33/73; down 0.5 30/73; down 0.75 20/73). No TGIF outcome could turn those failures into passes.
  3. The freeze was locked before C/X, and the TGIF stage would have run after it, so its absence cannot have influenced any frozen quantity.
* **Not done now, by instruction:** the stage has not been added, written or executed. If it is wanted later, it needs a separate design and your approval, and it would be exploratory only.

### 5.2 AAWF-F2 acceptance-criteria simulation (post hoc, analysis of the rule, not of data)

**Purpose.** Determine how often the frozen P1 FPR clause (held-out worst-of-10-conditions FPR ≤ 0.10 under the ROB α 0.10 rule) can be met by an **ideal** detector, i.e. one with no condition shift at all.

**Method** (`experiments/review_p2/analysis_p2.py::rob10_sim`, output in `data/colab_runs/aawf_f2_review/results_digest.json`, key `rob10_rule_simulation`):

| Element | Setting |
|---|---|
| Scores | authentic scores only. Held-out FPR does not depend on AI scores |
| Distribution | Gaussian; the **same distribution in all 10 conditions** (ideal: no degradation shift); exchangeable across photos |
| Dependence between conditions | one shared photo factor: z = √ρ·u_photo + √(1−ρ)·e_condition, with ρ ∈ {0.5, 0.8, 0.95} |
| Sample size | n = 119 photos; 5 outer folds by index modulo 5 (fold sizes 24/24/24/24/23, the same sizes as the sha256-ranked folds) |
| Threshold rule (frozen ROB) | per outer fold and condition: k = ⌊α·n_train⌋, τ_c = nextafter(s₍ₖ₊₁₎, +∞); τ = max_c τ_c; ties never flagged |
| Evaluation | held-out FPR per condition pooled over the 5 folds; wFPR = maximum over the 10 conditions |
| Replicates | 2,000 per (α, ρ); rng `default_rng(7)` |
| Operating points | α 0.10 (frozen P1 rule) and α 0.05 (the R3-D10-b erratum convention) |

**Results:**

| α | ρ | P(wFPR ≤ 0.10) | mean wFPR | 95th percentile wFPR |
|---|---|---|---|---|
| 0.10 | 0.50 | **0.408** | 0.099 | 0.109 |
| 0.10 | 0.80 | **0.333** | 0.100 | 0.109 |
| 0.10 | 0.95 | **0.264** | 0.101 | 0.118 |
| 0.05 | 0.50 / 0.80 / 0.95 | **1.000** | 0.048–0.050 | 0.059 |

**Interpretation:**
* **Operating-point variability.** Under α 0.10 the held-out worst-condition FPR sits on the 0.10 limit (mean 0.099–0.101). Its fold-to-fold and replicate variability (95th percentile 0.109–0.118) makes the clause a coin flip, or worse, even for an ideal detector.
* **Dependence.** Higher cross-condition correlation lowers the pass probability (0.41 → 0.26). Correlated conditions move their thresholds together, so the maximum over conditions stays above 0.10 more often.
* **Seeds.** P1 also had to hold in **all three crop seeds**.
  * If seeds were independent, the pass probability would be P³ = 0.018–0.068.
  * Crop seeds share photos, so the true value lies between P³ and P.
* **α 0.05** keeps the held-out wFPR at or below 0.10 in every replicate. This is the safety margin later adopted for R3-D10-b (erratum E1) and proposed for F3.

**Limitations of the simulation:**
1. **Post hoc.** It was done after the F2 results were known. It explains part of the failure; it cannot change the verdict and was not used to.
2. **Ideal detector only.** There is no degradation shift, no photo-level or fold-level clustering and no seed noise. Real data are less favourable: observed RA wFPR up to 0.20 and RT up to 0.27 exceed the ideal 95th percentile of 0.11–0.12.
3. **FPR clause only.** P1's other clauses (TPR ≥ 0.50, worst AUC, maximum increase) were not simulated. The α 0.05 operating points that would pass the FPR clause fail P1 on TPR (min TPR 0.40).
4. **ρ not estimated from data**; a plausible range was assumed.
5. **Continuous scores.** Ties in real scores are never flagged under the rule, which slightly lowers real FPR.

**Conclusion.** P1's FPR clause had low power at α 0.10. That is a design defect in the criterion, documented as a lesson. It does not account for the full failure: seed 0 wFPR was 0.15–0.27, validation 0.26, and the α 0.05 points failed on TPR. **The NOT FEASIBLE verdict stands.**

### 5.3 F2 validation (C) and FLUX (X): no saved per-image predictions; frozen-inference reproduction

* **What is missing.** The F2 package stored only **aggregate metrics** for C and X (`C_results.json`, `X_results.json`), not per-image scores or decisions.
  * This was a design shortcoming: earlier packages (F1, R3-D9) and R3-D10-b saved per-image scores.
  * As a result, C/X metrics could not be recomputed directly from stored predictions.
* **How they were reproduced** (`experiments/review_p2/replay_f2_cx.py`, output `data/colab_runs/aawf_f2_review/cx_replay.txt` / `.json`):
  1. **Inputs, all hash-verified and unchanged:**
     * the frozen F2 final models `final_s{0,1,2}.pkl`, covered by `freeze.json`;
     * the frozen F2 package's own inference functions (`PL.predict_set`, `FU.frozen_raw`);
     * the stored F1 C/X feature files (CLIP/DINOv2, 18 conditions, 3 seeds).
  2. **Inference only:** frozen models applied to the stored features, with no fitting or selection of any kind. The laptop's scikit-learn 1.9.1 loaded the Colab 1.6.1 pickles.
  3. **Independent metrics:** recomputed with separate code (mid-rank AUC, AP, per-condition FPR/TPR, wFPR, min TPR, Wilson).
  4. **Comparison** against the stored aggregates: **2,662 values × 3 seeds × 2 sets, 0 mismatches.**
* **Limits:**
  * The replay proves that the stored aggregates follow from the frozen models and stored features. It is not an independent re-execution of feature extraction.
  * TGIF (E) was not replayed, because the photo-to-variant mapping is not in the output (illustration only, no criterion).
* **For F3 (required):** every set must save per-image predictions (photo id, generator, condition, crop seed, class, raw score, calibrated probability, threshold, decision) together with a manifest hash.

---

## 6. Research limitations

1. **Sample size.**
   * Development: 119 photos. The second looks are small: 28 validation photos and 55 FLUX.
   * The FPR resolution on 28 photos is 1/28 = 3.6%. Every CI is wide, e.g. B1 FPR 5/73 [0.030, 0.151].
2. **Development reuse.**
   * The same 119 photos informed six successive designs.
   * C and X have been looked at by five experiments, so they are no longer pristine.
   * Every result is exploratory.
3. **Dataset confound.** The F2 gate fails (0.8345). Every detector result on these data inherits the smoothness confound.
4. **Generators.** Only three training generators and one unseen (FLUX). SDXL images are generated larger and downscaled, so the resize asymmetry is confounded with the generator.
5. **Degradations.** K_unk varies parameters and combinations of the same types. No new types were tested (reserved: blur ≥ 1.0, WebP, social chains).
6. **Frozen backbones only.** No fine-tuning (by design: CPU budget).
7. **Criteria design.**
   * F2's worst-of-10 FPR rule was not power-checked before freezing.
   * "Every seed" rules compound finite-sample noise.
8. **Missing artefacts:**
   * no per-image C/X predictions in F2;
   * the TGIF patch-map stage of R3-D10-b was not implemented.
9. **Local edits.** Global methods do not detect spliced edits, so no partial-edit claims can be made.

---

## 7. Reproducibility evidence

| Experiment | Package sha256 | Freeze / lock | Review record | Independent reproduction |
|---|---|---|---|---|
| R3-D8 | `e97d2459…e53e` | `selection_frozen.json` `2906e710…` | `data/colab_runs/r3d8_mitigation_review/` | 82/82 AUCs, max difference 0.0000; stage 0 exact |
| R3-D9 | `28c2a219…6cd02` | `042d144c…a714` (2026-11-25 18:58:45 UTC) | `data/colab_runs/r3d9_aligned_review/` | C scores re-predicted, max difference 1.1e-16; verdict identical |
| AAWF-F1 | `9ca52f8f…` | `37eb9157…3ee4` (2026-11-26 11:16:51 UTC) | `data/colab_runs/aawf_f1_review/` | all metrics and bootstrap CIs identical; Holm identical |
| R3-D10-a | `6769879a…` | `2a1dfca5…` (2026-11-26 15:43:09 UTC) | `data/colab_runs/r3d10a_review/` | verdict identical; M1 refit 0.8480 vs 0.8479 |
| AAWF-F2 | `027a427e…8703` | `58d48ede…9861` (2026-11-27 15:06:23 UTC) | `data/colab_runs/aawf_f2_review/` | S 75,346 values per seed, 0 mismatches; C/X replay 0 mismatches |
| R3-D10-b v2 | `f834a6c6…9ff3a` (v1 `93853f5c…` preserved) | `6020807b…` (2026-11-29 09:14:09 UTC) | `data/colab_runs/r3d10b_v2_review/` | S/C/X 0 mismatches; thresholds bit-exact |

* **Integrity:**
  * 62/62 checks (`data/colab_runs/p2_review_integrity.txt`);
  * both 2026-11-29 incoming folders hash-identical before and after the review (754 files);
  * all earlier incoming folders match their review records.
* **Review code** (re-runnable, read-only): `experiments/review_p2/`, plus each earlier review's scripts in its review folder.
* **Figures:** `reports/figures/p2_validation/`, plus the earlier figure folders referenced in each validation report.

---

## 8. Recommended future directions (for approval; nothing started)

| Priority | Direction | Rationale | Document |
|---|---|---|---|
| 1 | **AAWF-F3: degradation-aware CLIP/DINOv2 head training** on stored features (CPU) | The heads were trained on clean images only. Training on degraded copies of **both** classes is the untested standard remedy, and needs no new images | `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md` |
| 2 | **Smoothness-matched dataset pilot**, staged | The only direct test of M1 (does detection survive when smoothness is balanced?). Stage 0 uses existing images only | `docs/SHORTCUT_SMOOTHNESS_MATCHED_PILOT_PROPOSAL.md` |
| 3 | Pre-freeze power simulation of every criterion | Lesson from F2 P1 | built into the F3 design |
| 4 | Per-image prediction artefacts for every evaluation set | Lesson from F2 C/X | built into the F3 design |
| — | **Suspended or diagnostic only** | adaptive weighting suspended as a primary method (implementation and evidence preserved); reconstruction distance and low-level traces diagnostic only | — |
| — | **Not recommended now** | GPU fine-tuning; more adaptive variants; integrating R3-D10-b; spending the 28 test candidates; Tier B generation before a method passes; blockchain | — |

---

## 9. Source documents

| Experiment | Validation report | Design (approved / v1) |
|---|---|---|
| R3-D8 | `reports/PHASE2_R3D8_VALIDATION.md` | `docs/PHASE2_R3D8_MITIGATION_DESIGN.md` (`_v1`) |
| R3-D9 | `reports/PHASE2_R3D9_VALIDATION.md` | `docs/PHASE2_R3D9_ALIGNED_PAIR_DESIGN.md` (`_v1`) |
| AAWF-F1 | `reports/AAWF_F1_VALIDATION.md`, `reports/AAWF_F1_ROOT_CAUSE_ANALYSIS.md` | `docs/AAWF_FUSION_PILOT_DESIGN.md` (`_v1`) |
| R3-D10-a | `reports/PHASE2_R3D10A_VALIDATION.md` | `docs/PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN.md` (`_v1`) |
| AAWF-F2 | `reports/AAWF_F2_VALIDATION.md` | `docs/AAWF_F2_ROBUST_FUSION_DESIGN.md` (`_v1`) |
| R3-D10-b v2 | `reports/PHASE2_R3D10B_VALIDATION.md` | `docs/PHASE2_R3D10B_AEROBLADE_DESIGN.md` (`_v1`), `docs/PHASE2_R3D10B_ERRATUM_E1.md` |
| Cross-experiment | `reports/PHASE2_COMBINED_RESEARCH_ANALYSIS.md` | — |
