# AAWF-F3: degradation-aware CLIP and DINOv2 head training on stored features (DESIGN v5)

**Version 5, 2026-11-30.** v1–v4 are kept unchanged (`AAWF_F3_DEGRADATION_AWARE_DESIGN_v1.md` … `_v4.md`). Change log: `docs/F3_S1_V5_CHANGE_LOG.md`. Review memo: `reports/F3_S1_V5_DESIGN_REVIEW.md`.

**Status: DESIGN ONLY. Not implemented, not executed, no detector trained.** G1, G2, G3 are unchanged.

## v4 → v5 changes (G1, G2, G3 unchanged)

| # | Issue raised | Change | Section |
|---|---|---|---|
| V1 | T2 referred to 10% thresholds while the primary comparison uses ROB05, and the per-fold ROB05 thresholds were never stored | New §6.1a covers: why ROB10 is the numerical anchor; how ROB05 is reconstructed (re-execution of the F2 threshold computation on outer-training data only); four independent verifications; and the explicit statement that matching decisions and counts **bounds** but does not **determine** the threshold value. The F3 primary metrics use the reconstructed thresholds | §6.1, §6.1a |
| V2 | The simulation did not include the G2 increase clause, G1's multiple-testing requirement or the corrected comparator | Simulation re-run (`simulate_f3_criteria_v5.py`): calibrated to `RF@0.05|ROB05`; G2 increase clause included; Holm bracketed; thresholds re-estimated inside the bootstrap. Results in §9.5. The v1 simulation (§9.2–9.3) is kept as superseded | §9.5 |

## v3 → v4 changes (G1, G2, G3 unchanged)

| # | Issue found in the review | Change | Section |
|---|---|---|---|
| R1 | **Comparator mislabelled.** v3 named the comparator "F2 arm RF@0.05" but quoted wFPR 0.062 / min-TPR 0.403. Those numbers belong to a different stored F2 configuration, **RF\|ROB05** (weights chosen at α 0.10, threshold at α 0.05). RF@0.05\|ROB05 (weights and threshold both at α 0.05) has wFPR **0.056**, min-TPR **0.375**, AUC **0.940** (mean of 3 seeds) | Comparator fixed as **RF@0.05\|ROB05** (weights and threshold at the same α; recommended, needs approval); historical values corrected; the §9 simulation baseline (calibrated to RF\|ROB05) is flagged for re-calibration before freezing | §4.1, §9.0 |
| R2 | Selection objective wording | F1 `select_recipe` uses the **pooled** inner out-of-fold AUC (out-of-fold scores of the 4 inner folds concatenated, then one AUC), not the mean of fold AUCs | §4.1, §5.3 |
| R3 | Thresholds description incomplete | Exact F2 `fit_level1` mechanics: deployed Platt and weights are fitted on all outer-training level-1 rows; thresholds come from **level-1 cross-fitted** out-of-fold fused scores (4 inner folds of the outer-training photos) | §5.3 |
| R4 | No explicit leakage audit | Fold and fit map added: every fitted quantity, the rows it uses, its salt and the code it comes from | §5.6 |
| R5 | T2 not specified to the output level | T2 lists the exact stored F2 outputs to match, the pinned environment, and a pre-specified fallback (needs approval) | §6.1 |
| R6 | Simulated vs unsimulated clauses unclear | Table of which G1/G2/G3 clauses the §9 simulation covered: the G2 FPR-increase clause and G1's Holm requirement were **not** simulated | §9.0 |
| R7 | Aligned-CLIP (D3) and the condition estimator are inside the F2 code path | Both stay in **both** arms unchanged (clean-trained D3; estimator run but unused). Neither enters RF@0.05 (weights act on the D1 and D2 columns only), so the code path stays identical without affecting the contrast | §4.1 |

**Earlier history:**
* v2 → v3: selection harmonisation; RF solver corrected to `np_fix`; G2 formalised; LOFO/LOGO protocols; failure wording; T0 condition sets (`docs/F3_S1_V3_CHANGE_LOG.md`).
* v1 → v2: fixed primary contrast; per-seed reporting; simulation framed as design evidence; input authorisation; S0 diagnostics.

**Status: DESIGN DIRECTION APPROVED; G1, G2, G3 unchanged. NOT implemented, NOT packaged, NOT executed. No detector trained.**
* Implementation and execution require your separate approvals.

## v2 → v3 revision summary (kept for reference)

**v2 → v3** (details in the change log):
* **A3 (selection fairness):** both primary arms use the *same* model-selection procedure and search space. This is the original F1 rule.
  * The primary comparator is therefore exactly the reproduced F2 arm "RF@0.05" (T2).
  * A pooled-K_train selection rule is run for **both** arms as a sensitivity analysis.
  * The F2 method and its historical evidence are unchanged (§4.1, §5.3).
* **Fusion description corrected:** v2 called RF "level-1 logistic". The frozen F2 RF is the Neyman-Pearson **simplex-grid** weight search (`aawf_f2/solvers.py::np_fix`). Corrected throughout.
* **A4:** G2's FPR-increase clause defined mathematically (§6.0).
* **A5:** G6 (LOFO) and G7 (LOGO) protocols specified so that no selection, weighting, calibration or threshold uses the held-out family or generator (§5.5).
* **A6:** fixed report wording for failures of G4, G8 and G9 (§6.6).
* **A7:** K_train / K_unk / reserved conditions distinguished in T0 (§6.1).
* **A2:** definitions and reporting of G4–G10 clarified (§6.3). Their thresholds are unchanged.
* **A8, A9:** per-seed reporting and shortcut wording kept; gate 0.65 and 0.8345 FAIL unchanged.

**v1 → v2:**
* fixed primary contrast;
* per-seed reporting;
* simulation as design evidence only;
* input authorisation (duplicate folder refused);
* S0-informed diagnostics.

* No F3 code exists. The only code written is a *synthetic* criteria simulation (`experiments/f3_design/simulate_f3_criteria.py`). It reads no project data.
* Implementation starts only after your review and approval of this design and its criteria.
* Unchanged:
  * F2 gate 0.65;
  * CP2 not approved, Phase 3 not approved;
  * the 28 test candidates untouched; the Tier B plan protected; blockchain deferred.
* Adaptive weighting is **suspended as a primary method**; its implementation (F1, F2 packages) and evidence are preserved unchanged.
* Reconstruction distance (R3-D10-b) and low-level traces (R3-D10-a) are **diagnostic only** and are not F3 inputs.

---

## 1. Motivation

* **How the heads were trained so far.** In AAWF-F1 and AAWF-F2 the CLIP-F2 and DINOv2-F2 level-0 heads were trained on **clean images only** (`aawf_f1/fusion.py::fit_detector` uses `FEAT["clean"]`).
  * Robustness was attempted only *after* training: fusion weights, condition-adaptive gating, robust thresholds.
  * F2 showed that this leaves a two-sided problem: blur σ 0.8 raises authentic scores, and noise σ 4 hides AI evidence.
  * Robust thresholds trade one against the other. RF reached wFPR 0.123 with min-condition TPR 0.538; at the α 0.05 threshold (`RF|ROB05`), wFPR 0.062 but min-condition TPR 0.403.
* **The remedy F3 tests.** The standard remedy is to show the classifier degraded examples of **both** classes during training (e.g. Wang et al., CVPR 2020, blur + JPEG augmentation).
  * The stored F1 feature files already contain CLIP and DINOv2 embeddings for **every K_train and K_unk condition, both classes, 3 crop seeds**, for S (119), C (28) and X (55).
  * So F3 needs **no new images and no GPU**.

## 2. Hypotheses

* **H-F3 (main).** Training the CLIP and DINOv2 heads on degraded copies of both authentic and AI images (matched degradation distribution) improves worst-condition robustness **more than optimising fusion weights alone**.
  * Operationalised as: robust fixed fusion of degradation-aware heads (D-RF) has a higher **minimum per-condition TPR at a controlled worst-condition FPR** than robust fixed fusion of clean-trained heads (B-RF05, which is exactly the F2 RF method at α 0.05; §4.1).
  * And this does not lose clean-image performance beyond a margin.
* **H-F3a / H-F3b.** Degradation-aware CLIP (DA-CLIP) and degradation-aware DINOv2 (DA-DINO), each alone, improve on their clean-trained counterparts.
* **H-F3c** (direct form of "training beats weight optimisation"). Equal-weight fusion of degradation-aware heads (D-AVG, **no learned fusion weights**) beats B-RF (learned robust weights on clean heads).

**What F3 can and cannot show:**

| F3 can show | F3 cannot show |
|---|---|
| improved robustness to the **tested** degradations | **elimination of the dataset shortcut**. The 0.65 gate is a property of the data (0.8345 FAIL) and F3 does not change the data |
| reduced *measured* reliance on smoothness (diagnostics SD1–SD3, §7) | that the clean separation is generator evidence. That needs matched data (`docs/SHORTCUT_SMOOTHNESS_MATCHED_PILOT_PROPOSAL.md`) |
| behaviour under degradation types left out of training (leave-one-family-out) | behaviour under truly new degradation types (blur ≥ 1.0, WebP, social chains), which stay reserved |

**Why the distinction matters.** Degradation-aware training could become *invariant* to blur while still using "intrinsic smoothness of the scene rendering" as its cue. The robustness verdict and the shortcut diagnostics are therefore reported **separately**, and the report wording is constrained (§7.3).

## 3. Data and inputs (read-only, hash-verified)

| Input | Source | Use |
|---|---|---|
| CLIP/DINOv2 features, S, 18 conditions × 3 seeds, A and F, views Vg/Vn | `data/incoming/aawf_fusion_p1/features/S/*.npz` (hashes in `data/colab_runs/aawf_f1_review/review_record.json`) | all fitting, selection, calibration, thresholds and criteria |
| Same for C (28) and X (55 FLUX) | `.../features/C`, `.../features/X` | after the freeze: exploratory second looks only |
| 17 measurement features per image and condition | `.../features/*/*__meas.npz` | shortcut diagnostics only (§7); **never** model inputs |
| F1/F2 folds, level-0 out-of-fold scores, frozen F2 models | `data/incoming/aawf_fusion_p1/S/folds_s*.json`, `zout_s*.npz`; `data/incoming/aawf_fusion_p2/` | baseline reproduction (T1, T2) |

**Notes on the inputs:**
* **Not used:**
  * the 28 test candidates, which have no stored features: the package asserts their absence and refuses any id from `frozen_test_split.json`;
  * TGIF (no local-edit claims);
  * R3-D9 aligned CLIP (D3), dropped as weak: F2 AUC 0.737;
  * reconstruction and residual scores.
* **C and X are not pristine.** Both have been seen by five earlier experiments. They remain exploratory and are never used for selection.
* **Authorised input folder: `data/incoming/aawf_fusion_p1/` only.**
  * Every file is verified against `data/colab_runs/aawf_f1_review/review_record.json` (244 files).
  * The byte-identical duplicate `data/incoming/aawf_fusion_p1(1)/` (inventory: `data/colab_runs/repo_integrity/aawf_fusion_p1_duplicate.txt`) is unstaged, excluded locally from Git, and **refused by path** in the F3 code.

## 4. Arms

### 4.1 Primary comparison (fixed by decision 1; selection harmonised in v3)

| | Comparator **B-RF05** | Treatment **D-RF05** |
|---|---|---|
| CLIP / DINOv2 head training rows | clean only (A and F, clean condition) | clean + 9 degraded K_train conditions, A and F, matched (§5.1) |
| Head model, scaling | StandardScaler + class-balanced logistic regression | **identical** |
| Model-selection procedure and search space | the F1 rule (`aawf_f1/fusion.py::select_recipe`): view ∈ {Vg, Vn}, C ∈ {0.01, 0.1, 1, 10}; 4 photo-grouped inner folds of the photos being fitted; maximise the **pooled** inner out-of-fold **clean A-vs-F AUC**; ties → smaller C, then Vg; recipes re-selected inside every level-0 cross-fit fold exactly as F1 `level0_cross` | **identical procedure, objective, search space and tie-breaks.** The selection objective is evaluated on the same clean inner-validation rows; only the training rows of each candidate fit differ |
| Level-0 calibration | per-detector Platt on level-1 training rows pooled over K_train (F2 `calibrators`) | **identical** |
| Fusion | F2 arm **RF@0.05**: `np_fix(Z[:, (D1, D2)], α = 0.05)`, i.e. simplex-grid weights maximising TPR at the ROB05 threshold, lexicographic tie-break (TPR, min-condition TPR, AUC, DINOv2 weight) | **identical code, imported unchanged from the frozen F2 package** |
| Operating point | **ROB05** threshold of the RF@0.05 score (the stored F2 metric key `RF@0.05\|ROB05`, identical to `RF@0.05\|OWN`) | **identical** |
| Other components on the F2 code path | aligned CLIP (D3, clean-trained, R3-D9 recipe) and the condition estimator run as in F2 but do not enter RF@0.05 | **identical** (D3 stays clean-trained in both arms) |
| Thresholds | ROB05 from inner out-of-fold authentic scores | **identical rule** |
| Folds, seeds, photos | F1/F2 outer folds, seeds 0–2, 119 S photos | **identical** |

**Why this is fair.**
* The two arms run the same pipeline with the same search space and the same selection objective. The **only** difference is which rows each level-0 fit is trained on.
* Using the clean-AUC objective for both is **conservative for the treatment**: degradation-aware heads are not tuned for robustness, so a G1 pass cannot come from a more favourable selection rule.

**How the comparator relates to the reproduced F2 baseline.**
* Clean training rows with the F1 selection rule and the F2 RF@0.05 fusion at ROB05 is **exactly** the stored F2 configuration `RF@0.05|ROB05`.
  * Historical S values (mean of 3 seeds; per seed 0 / 1 / 2): AUC 0.940 (0.935 / 0.936 / 0.949); wFPR **0.056** (0.059 / 0.050 / 0.059); min-TPR **0.375** (0.429 / 0.353 / 0.345); FPR increase 0.045 (0.042 / 0.042 / 0.050); K_unk wFPR 0.062, K_unk min-TPR 0.431.
* **Not the comparator:** the frequently quoted "RF conservative α 0.05" row of the F2 report (wFPR 0.062, min-TPR 0.403, AUC 0.945) is `RF|ROB05`: weights chosen for α 0.10 and evaluated at the α 0.05 threshold.
  * Using it would mean optimising the fusion weights for a different operating point from the one evaluated, in both arms.
  * v4 therefore uses `RF@0.05|ROB05` (needs your approval; the alternative is in the review memo §1.1).
  * `RF|ROB05` is reproduced and reported as a second reference row.
* T2 requires F3 to reproduce that arm bit-exactly. The primary comparator is therefore the historical F2 method itself, recomputed, not a new baseline.
* The historical F2 RF at ROB10 (`RF|ROB10`, wFPR 0.123) and `RF|ROB05` are reproduced (T2) and reported as **reference rows only**.
* **Nothing in the F2 package, method, outputs or verdict is changed.** F3 imports the frozen F2 and F1 code read-only after hash verification, and implements only a wrapper that changes the training rows.

**Selection-rule sensitivity (diagnostic, both arms).**
* Both arms are re-run with an alternative common selection objective: **mean inner out-of-fold AUC pooled over the 10 K_train conditions**. These are B-RF05-pool and D-RF05-pool.
* The search space, tie-breaks and everything else are unchanged.
* B-RF05-pool is a *new* clean-trained configuration, not the F2 method. It is labelled as such and never used for G1–G3.
* Δ min-TPR (D − B) under this rule is reported per seed. A difference in conclusion triggers the qualifier SELECTION-SENSITIVE (§6.5).

* **Comparison scope.** All other arms are secondary or diagnostic, and none can replace this comparison.

### 4.2 All arms

All arms use the same outer folds as F1/F2 (identical sha256 rule and salt), so every comparison is **paired** on the same photos and folds.

| Arm | Level-0 training data | Fusion | Role |
|---|---|---|---|
| **B-CLIP, B-DINO** | clean only (exact F1 code path and selection rule) | — | baseline reproduction (T1); single-detector comparators (G8) |
| **B-RF05** | clean only | F2 RF at α 0.05 (`np_fix`), unchanged | **primary comparator, the "fusion weights alone" arm**; equals the F2 arm RF@0.05 (T2) |
| B-RF10 (reference) | clean only | F2 RF at α 0.10, unchanged | historical F2 RF reproduction (T2); reference row only |
| **DA-CLIP** | clean + 9 degraded K_train conditions, both classes; F1 selection rule | — | item 2 |
| **DA-DINO** | same | — | item 3 |
| **D-RF05** | DA-CLIP + DA-DINO | F2 RF at α 0.05 (`np_fix`), identical to B-RF05 | item 4, **primary** |
| B-RF05-pool, D-RF05-pool (diagnostic) | as B-RF05 / D-RF05 | as B-RF05 | selection-rule sensitivity: pooled-K_train AUC objective for both arms |
| **D-AVG** | DA-CLIP + DA-DINO | fixed weights (0.5, 0.5) on the calibrated logits; ROB05 threshold (no weight search) | H-F3c (G9) |
| D-RF05-half (secondary) | clean rows total weight 0.5, degraded rows 0.5 | as D-RF05 | clean-weighting sensitivity; never selected over D-RF05 |
| D-RF05-LOFO-h and B-RF05-LOFO-h, h ∈ {blur, resize, jpeg, noise} | D: clean + (K_train minus h); B: clean only | `np_fix` and ROB05 on K_train minus h only | unseen degradation **type** (G6; §5.5) |
| D-RF05-LOGO-g and B-RF05-LOGO-g, g ∈ {SDXL, PixArt, SD3.5} | photos of the two other generators only | as D-RF05 / B-RF05, fitted on the two other generators only | unseen **generator** within S (G7; §5.5) |

* **Arm names.** The v2 names B-RF / D-RF denote B-RF05 / D-RF05 throughout.
* **Operating points:**
  * **ROB05 (primary)**: per-condition finite-sample thresholds at α_t = 0.05, maximum over K_train conditions. It needs no condition knowledge at test time.
  * ROB10: diagnostic.
  * Per-cell thresholds: diagnostic and oracle-like, not deployable.

## 5. Training and validation protocol (items 5–9)

### 5.1 Matched degradation distribution (item 6)
* **Same conditions, both classes.** Each training photo contributes its authentic image A and its F2 image F under **the same 10 K_train conditions** and the **same crop seed**.
  * Each condition therefore has exactly a 1:1 class ratio.
  * The condition carries **zero** information about the label by construction. This avoids the F1/F2 leak-accuracy conflict.
* **Sample weights:** uniform over (photo, condition, class). Every photo has equal total weight. D-RF-half is the only pre-specified alternative.
* **Fixed parameters.** Degradation parameters are the stored fixed values, so there is no parameter tuning and no random augmentation to select.

### 5.2 Photo-grouped nested validation (item 7)
* **Outer loop:** 5 folds over the 119 photos (F1/F2 sha256 rule). **Inner loop:** 4 folds inside each outer-training set.
* **Grouping:** a photo's A, F, all 18 conditions and all 3 crop seeds are always in the same fold. Runtime assertions check this for every fit (as in F1: 25 assertions per seed).
* **Seeds:** crop seeds 0, 1, 2 are separate replicates. Training and scoring use the same seed's features. Seeds are never mixed inside a fit.

### 5.3 Training-only fitting (item 8)

| Step | Fitted on | Rule |
|---|---|---|
| Feature scaling | each fit's own training rows | StandardScaler inside the pipeline (as F1) |
| Model selection (view Vg/Vn, C ∈ {0.01, 0.1, 1, 10}) | inner out-of-fold scores of the photos being fitted | **one rule for both primary arms**: the F1 rule (maximise the pooled inner out-of-fold clean A-vs-F AUC; ties → smaller C, then Vg; re-selected in every inner fold as F1). Sensitivity arms use the pooled-K_train AUC objective, again for both arms |
| Level-0 calibration | level-1 training rows (nested inner out-of-fold level-0 scores of the outer-training photos), pooled over K_train | per-detector Platt (F2 `calibrators`) |
| Fusion weights | the same rows | F2 `np_fix`: simplex grid, maximise TPR at ROB05, lexicographic tie-break; no condition input |
| Fused-score calibration (reporting only, G10) | inner out-of-fold fused scores | Platt, pooled over K_train. Does not affect any decision or threshold |
| Thresholds | **level-1 cross-fitted** out-of-fold fused scores of the outer-training photos (F2 `fit_level1`: Platt and `np_fix` refitted on 3 of 4 level-1 inner folds, the 4th scored), authentic rows per condition | ROB rule: k = ⌊α·n⌋, τ_c = nextafter(s₍ₖ₊₁₎), τ = max_c τ_c over K_train; ties never flagged. The deployed outer-fold Platt and weights are refitted on all outer-training level-1 rows |
| Final models (for C/X) | all 119 S photos, same rules | written to the freeze before C/X are loaded |

**Held-out rows.** No outer-held-out row ever enters selection, scaling, weighting, calibration or thresholding.

### 5.4 Conservative threshold target with an evaluation margin (item 9)
* **Target and limit.** The target is α_t = **0.05** per condition (ROB05). The evaluation limit for worst-condition FPR is **0.10**.
* **Why this margin.** The margin absorbs finite-sample and fold-to-fold variability.
  * In the F2 rule simulation, an ideal detector at α_t 0.05 stayed ≤ 0.10 in 100% of replicates.
  * At α_t 0.10 it did so in only 26–41% (`results/reports/PHASE2_CONSOLIDATED_RESEARCH_REPORT.md` §5.2).

### 5.5 Held-out-family (G6) and held-out-generator (G7) protocols

**Common rule.** A held-out family or generator is **absent from every fitted quantity**: training rows, model selection, calibration, fusion weights and thresholds. It appears only in evaluation rows.

**LOFO (G6), for each family h:**
* **Families:**

  | Family | K_train conditions |
  |---|---|
  | blur | blur 0.4, blur 0.8 |
  | resize | down 0.5, down 0.75, up 1.5 |
  | jpeg | jpeg 60, jpeg 80 |
  | noise | noise 2, noise 4 |

* **Folds:** the same outer and inner folds as the primary analysis.
* **D-RF05-LOFO-h:** the heads are trained on clean + (K_train minus h).
  * Model selection uses the F1 clean-AUC rule, which evaluates clean rows only, so h is never seen. Recipes are re-selected inside each LOFO fit; no recipe is reused from the primary arm.
  * Platt, `np_fix` weights and ROB05 thresholds use level-1 rows of the conditions in K_train minus h only. τ = max over c ∈ clean ∪ (K_train minus h).
* **B-RF05-LOFO-h:** clean-trained heads (identical to B-RF05), but Platt, weights and thresholds are fitted on K_train minus h, so the comparator is equally blind to h.
* **Evaluation:** outer-held-out photos, conditions c ∈ h.
  * FPR_h = max_{c∈h} FPR_c and minTPR_h = min_{c∈h} TPR_c, per seed and as the mean over seeds.
  * K_unk conditions that contain a component of h (e.g. blur 0.6, blur 0.4 + jpeg 70, blur 0.8 + down 0.75 for blur) are reported separately as "h-related unseen". They are **not** part of G6.
* **Runtime assertions:**
  * no row with cond ∈ h enters any fit or threshold;
  * the set of conditions used for τ is logged per fold.

**LOGO (G7), for each generator g:**
* **Split:** the outer split is by generator. Training photos are all S photos of the two other generators; evaluation photos are all S photos of g (its A and F images). Grouping is by photo, as always.
* **Inner loop:** 4 photo-grouped folds over the training-generator photos (sha256 rule with salt `aawf_f3|logo|<g>`). They provide recipe selection (F1 rule), nested out-of-fold level-0 scores, Platt, `np_fix` weights and ROB05 thresholds.
  * Everything uses **training-generator photos only**.
  * The final heads for the evaluation are refit on all training-generator photos with the selected recipes.
* **Arms:** D-RF05-LOGO-g (degradation-trained) and B-RF05-LOGO-g (clean-trained), with identical procedures.
* **Evaluation per seed:**
  * clean AUC on g;
  * FPR at ROB05 (worst over K_train conditions) on g's authentic photos;
  * min-TPR on g's AI images.
* **Note:** g's authentic photos are COCO photos never used in training, so their FPR is an unseen-photo FPR.
* **Runtime assertions:** no photo of g appears in any fit, selection, calibration or threshold.

### 5.6 Fold and fit map (leakage audit; identical for B-RF05 and D-RF05)

For outer fold o (5 folds; `F1.folds(groups, 5, "outer")`) and seed s. "tr" = the outer-training photos; "te" = the outer-test photos.

| Fitted quantity | Rows used | Fold assignment / salt | Code | Can te influence it? |
|---|---|---|---|---|
| Level-0 recipes for the outer-fold heads | tr photos only (clean rows scored for selection) | inner 4 folds of tr, salt `sel|o` | `select_recipe` | no |
| Outer-fold level-0 heads (scaler + logistic regression) | tr photos (B: clean A/F; D: clean + 9 degraded K_train A/F) | — | `fit_detector` (D: wrapper changing training rows only) | no |
| Level-1 rows (level-0 out-of-fold scores of tr) | tr photos, K_train conditions | `level0_cross`: 4 folds of tr, salt `inner|o`; recipes re-selected per fold (`inner|o|sel j`) | `level0_cross` | no |
| Level-1 cross-fit folds | tr photos | `C.folds(·, 4, "f2|o")` (data-independent) | `fit_level1` / `ES.select` | no |
| Per-detector Platt, RF weights (deployed) | all tr level-1 rows | — | `calibrators`, `np_fix` | no |
| ROB05 thresholds | level-1 cross-fitted out-of-fold fused scores of tr (authentic, K_train) | level-1 cross-fit folds | `thresholds` / `tau_rob` | no |
| Evaluation | te photos, all 18 conditions | — | `predict` | evaluation only |

**Further guarantees:**
* Every fold assignment is a function of photo id and salt only (sha256 rank). So the folds are identical across arms, seeds and runs.
* A photo's A, F, all conditions and all crop seeds share a fold.
* Runtime assertions check that no te photo index appears in any fitted object's training indices.

**Remaining non-fold reuse (disclosed).** F3's design was informed by F1/F2 results on the same 119 photos. This is development reuse, not fold leakage, and it is why every F3 result is exploratory.

## 6. Proposed acceptance criteria (draft for approval; simulated in §9; not frozen)

### 6.0 Per-seed reporting (mandatory)
* **Every** primary and secondary quantity is reported **per seed (0, 1, 2)** and as the mean over seeds, with per-seed photo-bootstrap CIs:
  * Δ min-TPR; wFPR; max FPR increase; clean AUC and ΔAUC; worst-condition AUC;
  * per-condition FPR/TPR; K_unk, LOFO and LOGO results; calibration.
* **Where seeds enter the decisions:**
  * Decisions use the pre-specified rules below: mean over seeds plus the every-seed clauses of G1 and G2.
  * No seed may be dropped or selected after the fact.

**Shared conventions:**
* CI = photo bootstrap 95%, B = 2000, `default_rng(0)`, **with ROB thresholds re-estimated inside every bootstrap replicate** from the resampled out-of-fold training scores (see §9.3 for why).
* Primary quantities are the **mean over the 3 crop seeds**, plus explicit seed-stability clauses. F2's "every seed passes everything" rule compounded noise (§5.2 of the consolidated report).
**Definitions** (for arm m and seed s; all on outer-held-out rows of the 119 S photos; τ_i is photo i's outer-fold ROB05 threshold):

| Quantity | Definition |
|---|---|
| FPR_{s,c} | (1/119) Σ_i 1[f_m(A_i, c, s) ≥ τ_i] |
| TPR_{s,c} | (1/119) Σ_i 1[f_m(F_i, c, s) ≥ τ_i] |
| wFPR_s | max_{c∈K_train} FPR_{s,c} |
| min-TPR_s | min_{c∈K_train} TPR_{s,c} |
| **inc_s (G2 FPR increase)** | max_{c∈K_train} (FPR_{s,c} − FPR_{s,clean}). Since c = clean is included, inc_s ≥ 0. This is the same quantity as the stored F2 `dmax` (the maximum of `per_condition[c].fpr_increase`) |
| G2 clause | **(1/3) Σ_s inc_s ≤ 0.08** |
| Mean-over-seeds quantities | (1/3) Σ_s of the per-seed value. Every per-seed value is reported (§6.0) |
| AUC_{s,c} | Mann-Whitney AUC between f_m(A_i, c, s) and f_m(F_i, c, s) over the 119 photos (ties counted ½). Clean AUC = AUC_{s,clean} |
| worst-AUC_s | min_{c∈K_train} AUC_{s,c} |
| K_unk analogues | the same definitions over the 8 K_unk conditions, using the **same** K_train-fitted τ_i |

* min-TPR = minimum per-condition TPR over the 10 K_train conditions; wFPR = maximum per-condition FPR.
* The inc clause of G2 was not part of the §9 simulation, which simulated wFPR only. This is disclosed. Its threshold is unchanged from v1/v2.

### 6.1 Technical gates (implementation; not scientific evidence)

| Gate | Requirement |
|---|---|
| T0 | (a) all input hashes equal the F1/F2 review records; the input folder is `data/incoming/aawf_fusion_p1/` only (the duplicate path is refused). (b) Test-candidate ids are absent. (c) **Condition sets:** **K_train** (10) is the only set allowed in any training row, selection objective, calibration, fusion weight or threshold. **K_unk** (8) has stored features and is used **only as evaluation rows** for G5 and the "h-related unseen" reports; a code assertion rejects any K_unk row in a fit. **Reserved** conditions (blur σ ≥ 1.0, WebP, social-media chains) have **no stored features**: they are never generated, loaded, evaluated or requested, and a request raises an error. (d) C and X are not opened before the freeze (T4) |
| **T1** | B-CLIP / B-DINO out-of-fold level-0 scores reproduce the stored F1 `zout_s*` exactly (max abs diff = 0) in every seed |
| **T2** | B-RF05 reproduces the stored F2 configuration **RF@0.05\|ROB05**, and the reference rows reproduce **RF\|ROB05** and **RF\|ROB10**, in every seed. Exact outputs, threshold reconstruction, verification and fallback: **§6.1a** |
| T3 | fold-grouping assertions all pass; every (photo, condition, class, seed) scored exactly once per arm |
| T4 | freeze written before C/X are loaded; code refuses C/X without a verified freeze |
| T5 | per-image prediction files complete for S, C and X (§8) |

A failed T-gate gives **NOT EVALUABLE**, and no scientific statement is made.

### 6.1a T2 in detail: stored outputs, the missing ROB05 thresholds, and verification

**What F2 stored, per seed** (all read-only; never modified):

| Stored output | Contents | Thresholds? |
|---|---|---|
| `S/recs_s{s}.json` | per outer fold: fusion weights of every method (including `RF@0.05`, `RF`); `thr_ROB10` of every method | **ROB10 values only**, numerically |
| `S/flat_s{s}.npz` | per held-out row (photo × condition × class): fold, fused scores (`scores|RF@0.05`, `scores|RF`, …), decisions (`dec|RF@0.05|ROB05`, `dec|RF|ROB05`, `dec|RF|ROB10`, …) | decisions only |
| `S_results.json` | per-condition confusion counts and metrics for every method and operating point | no |

**1. Why T2 uses the ROB10 thresholds although the primary comparison uses ROB05.**
* In F2, both thresholds of a method are computed by the **same function** (`pipeline.thresholds` → `core.tau_rob`), from the **same vector**: the level-1 cross-fitted out-of-fold fused scores of the outer-training photos (`fit_level1`, `oof[m]`).
* The only difference is α (0.10 vs 0.05). ROB10 is the **only threshold F2 saved as a number**.
* Reproducing it exactly is therefore the one available **numerical anchor** for the reconstructed score vector from which ROB05 is computed.
* It shows that the reconstructed vector agrees at the order statistics that determine τ₁₀, one per condition and then the maximum. It does not by itself prove agreement at the order statistics that determine τ₀₅. That is why V2–V4 below are also required.

**2. How the missing ROB05 thresholds are reconstructed.**
* By **re-executing the F2 S-stage computation**: frozen F2 package, hash-verified, pinned environment, identical salts and folds.
* For each seed s and outer fold o:
  1. rebuild the level-1 rows of the outer-training photos;
  2. run `fit_level1` (level-1 cross-fit: Platt and `np_fix` refitted on 3 of 4 level-1 folds, the 4th scored) to obtain the cross-fitted out-of-fold fused scores `oof["RF@0.05"]`;
  3. compute τ₀₅(s, o) = max over the 10 K_train conditions of nextafter(s₍ₖ₊₁₎, +∞), with k = ⌊0.05·n_c⌋ over the authentic rows of condition c. This is the F2 rule exactly.
* It is the same computation F2 performed at run time, whose result produced the stored ROB05 decisions but was not saved.
* Never used: interpolation, interval midpoints, or values inferred from decisions.

**3. Data used.** **Only permitted training data.**
* The level-1 rows come from the outer-training photos of fold o of the 119 S photos. The outer-test photos, C, X, TGIF and the reserved photos are not used.
* This is the same data F2 used, and the fold map in §5.6 applies unchanged.

**4. Independent verification** (all four required):

| ID | Check | What it establishes |
|---|---|---|
| **V1** | reconstructed τ₁₀(s, o) for RF@0.05 and RF equals the stored `thr_ROB10` exactly (15 values per method) | **numerical** agreement of the reconstructed cross-fitted score vector at the τ₁₀ order statistics |
| **V2** | the review recomputes τ₀₅(s, o) from the reconstructed `oof` vector with **separate code** (an independent implementation of the finite-sample rule), and it is identical | that τ₀₅ follows from that vector by the frozen rule, with no implementation error |
| **V3** | τ₀₅(s, o) lies inside the **decision-implied interval** (max held-out score decided 0, min held-out score decided 1] computed from the stored `dec|RF@0.05|ROB05` | consistency with what F2 actually decided |
| **V4** | all stored per-row decisions `dec|RF@0.05|ROB05`, `dec|RF|ROB05`, `dec|RF|ROB10` and all per-condition counts in `S_results.json` are reproduced | identical decisions and metrics |

**Design check, already done on stored outputs** (read-only; `experiments/f3_design/f2_threshold_intervals.py` → `data/design_sims/f2_rob_threshold_intervals.json`):
* the stored ROB05 decisions imply a valid interval in all 15 seed × fold cases;
* the stored ROB10 thresholds lie inside their own decision-implied intervals in 15/15 cases, which supports V3 as a check.

**5. Decisions are not threshold values.**
* Matching decisions and counts constrains each τ₀₅ only to the interval between two adjacent held-out scores.
* In the stored F2 data these intervals have widths of **0.0011 to 0.137** (median 0.012) on the fused-score scale. **Every value inside an interval produces identical decisions.**
* V3 and V4 therefore **cannot** establish the exact numerical threshold. Numerical exactness rests on V1 (the anchor), V2 (independent recomputation) and the deterministic, bit-exact re-execution.
* If re-execution is only reproduced at decision level (fallback below), the ROB05 values are reported as "**reconstructed, decision-consistent; numerical exactness not established**".

**6. Use in the F3 primary metrics.**
* **Yes.** B-RF05's primary metrics (wFPR, min-TPR, increase, AUC, G1–G3) use exactly the reconstructed per-fold τ₀₅(s, o) from step 2.
* D-RF05 uses its own τ₀₅ computed by the identical function on its own outer-training data.
* Historical F2 values are used **only** as T2 targets, never as F3 results.
* F3 stores every per-fold threshold (ROB05 and ROB10, both arms) numerically, which removes the gap in the F2 record.

**7. Pass rule and fallback** (the fallback needs approval):
* **T2 passes** if V1 (exact), V2, V3, V4, exact weights and exact per-row scores all hold.
* **Fallback:** if differences are purely floating-point (max |Δscore| ≤ 1e-9, |Δτ₁₀| ≤ 1e-9) and V2, V3, V4 and the weights hold, T2 is "reproduced at decision level" and F3 proceeds with that label.
* **Otherwise:** NOT EVALUABLE.
* Historical F2 outputs are never modified, re-labelled or re-derived.

### 6.2 Primary criteria (all required for SUPPORTED)

| ID | Criterion | Requirement |
|---|---|---|
| **G1** robustness gain over fusion weights alone (H-F3) | Δ min-TPR at ROB05 on K_train, D-RF − B-RF | mean over seeds ≥ **0.10**; CI lower > 0; **every seed Δ ≥ 0.05**; H1 rejected after Holm (H1–H4, one-sided α 0.05) |
| **G2** FPR control (item 9) | D-RF wFPR at ROB05 on K_train | mean over seeds ≤ **0.10**; every seed ≤ 0.125; mean max FPR increase over clean ≤ 0.08 |
| **G3** clean non-inferiority (item 10) | clean AUC, D-RF − B-RF | CI lower ≥ **−0.02** (non-inferiority margin 0.02) |

### 6.3 Key secondary criteria (qualify the verdict; cannot rescue a failed primary)

| ID | Criterion | Requirement |
|---|---|---|
| G4 | worst-condition AUC (item 11) | mean over seeds of worst-AUC_s(D-RF05) ≥ 0.85 **and** ≥ the same quantity for B-RF05 − 0.01 (point estimates; CI reported) |
| G5 | unseen parameter/combination degradations K_unk (item 12) | with K_train-fitted thresholds: mean K_unk wFPR(D-RF05) ≤ 0.12; Δ K_unk min-TPR (D-RF05 − B-RF05) mean ≥ 0.10, CI lower > 0, every seed ≥ 0.05 (tightened after §9) |
| G6 | unseen degradation **type** (LOFO, §5.5) | for **each** family h: mean over seeds FPR_h(D-RF05-LOFO-h) ≤ 0.15 **and** minTPR_h(D-RF05-LOFO-h) ≥ minTPR_h(B-RF05-LOFO-h). Reported per family and per seed; passes only if all four families pass |
| G7 | unseen generator within S (LOGO, §5.5) | for **each** generator g: mean over seeds clean AUC(D-RF05-LOGO-g) ≥ 0.85 **and** mean wFPR at ROB05 on g's authentic photos ≤ 0.15. The comparator B-RF05-LOGO-g is reported alongside; passes only if all three generators pass |
| G8 | single-detector gains (H2, H3) | each head alone at its own ROB05 threshold: Δ min-TPR (DA-CLIP − B-CLIP) > 0 and (DA-DINO − B-DINO) > 0, one-sided photo-bootstrap p rejected after Holm over H1–H4. Reported per head; "pass" needs both |
| G9 | training beats weight optimisation, directly (H4 = H-F3c) | Δ min-TPR (D-AVG − B-RF05) > 0 at ROB05, one-sided photo-bootstrap p rejected after Holm over H1–H4 |
| G10 | calibration (qualifying) | equal-count 10-bin ECE of the Platt-calibrated D-RF05 probability: pooled over K_train rows ≤ 0.05, and max over K_train conditions ≤ 0.10 (mean over seeds) |

**Hypothesis tests.**
* H1 (G1), H2 and H3 (G8), and H4 (G9) are one-sided photo-bootstrap tests of Δ min-TPR > 0 on the mean over seeds, with thresholds re-estimated in each replicate (B 2000): p = (1 + #{Δ*_b ≤ 0}) / (B + 1).
* Holm is applied over H1–H4 at family-wise α 0.05.

**Reporting of G4–G10.**
* Every secondary criterion is reported with per-seed values, mean over seeds, photo-bootstrap CI, comparator value and pass/fail flag, in a single table.
* Failing secondaries never change a primary result and never support a "no effect" or equivalence claim.

### 6.4 Exploratory, after the freeze (no criterion)
* **C (28 validation photos) and X (55 FLUX):** AUC, per-condition FPR/TPR, wFPR and min-TPR at the frozen thresholds, for all arms. Reported with Wilson CIs.
* These sets have been seen before (§3), so they cannot confirm anything.

### 6.5 Verdict rule (pre-specified)

| Verdict | Condition |
|---|---|
| NOT EVALUABLE | any T-gate fails |
| **DEGRADATION-AWARE TRAINING SUPPORTED** | G1 ∧ G2 ∧ G3. A qualifier is added for each failed secondary (wording in §6.6): G4 → "WORST-CONDITION SEPARATION BELOW TARGET"; G5/G6 → "LIMITED UNSEEN-DEGRADATION GENERALISATION"; G7 → "GENERATOR-SPECIFIC"; G8 → "GAIN NOT SHOWN FOR <head(s)>"; G9 → "TRAINING-ALONE ADVANTAGE NOT SHOWN"; G10 → "NOT CALIBRATED"; selection sensitivity (§4.1) → "SELECTION-SENSITIVE" |
| PARTIAL: ROBUSTNESS AT A COST | G1 passes, but G2 or G3 fails |
| NOT SUPPORTED | G1 fails |

**SELECTION-SENSITIVE** is added when the pooled-K_train sensitivity arms give a mean Δ min-TPR (D − B) < 0.05, or a different sign from the primary.

**Every verdict carries the shortcut statement from §7.3.** No verdict implies Tier B, CP2, deployment or shortcut elimination. The F2 gate stays 0.65, and the 0.8345 FAIL stands in every outcome.

### 6.6 Fixed report wording for secondary failures (G4, G8, G9)

The values in brackets are filled in from results. The wording is otherwise fixed before the freeze.

| Failure | Report text |
|---|---|
| **G4** | "Worst-condition separation below target: D-RF05's worst per-condition AUC was [x] (seed range [a–b]) in condition [c], against the 0.85 target [and/or more than 0.01 below the comparator's [y]]. The operating-point gain (G1) does not extend to threshold-free separation in every condition." |
| **G8** | "Gain not shown for [CLIP / DINOv2 / both]: as a single detector, the degradation-trained [head] did not show a higher minimum-condition TPR than its clean-trained counterpart (Δ [x], Holm p [p]). The fused result cannot be attributed to [that head] individually. This does not show that the head is unaffected by degradation-aware training." |
| **G9** | "Training-alone advantage not shown: equal-weight fusion of degradation-trained heads, without fusion-weight optimisation, did not exceed the clean-trained robust fixed fusion (Δ [x], Holm p [p]). The evidence therefore does not show that degradation-aware training *alone* outperforms fusion-weight optimisation. The primary result (G1) concerns degradation-aware training combined with the identical robust fixed fusion." |
| **All** | Failures are stated as "not shown" and never as "no effect", "equivalent" or "harmful", unless a pre-specified test for harm was run, and none is. |

## 7. Distinguishing robustness from shortcut elimination

### 7.1 Shortcut diagnostics (descriptive; reported for B and D arms; never change the verdict)

| ID | Diagnostic | Reading |
|---|---|---|
| SD1 | **cross-condition stress AUC:** clean AI vs blur 0.8 authentic, and clean AI vs down 0.5 authentic | the probability that a smoothed authentic photo scores below a clean AI image. Low values mean "smoother = AI" ranking |
| SD2 | within-class Spearman of the fused score with `hf_ratio`, `log_lap_var`, `log_tenengrad` (clean authentic and clean AI separately) | residual smoothness dependence inside a class |
| SD3 | smoothness-overlap AUC: overlap-weighted clean AUC using an out-of-fold propensity from the 17 measures | separation that remains where smoothness distributions overlap |
| SD4 | the F2 dataset gate | **unchanged by construction** (0.8345, FAIL). Restated in every F3 report |

* **Reporting.** SD1–SD3 are reported **per head** (CLIP, DINOv2) and for the fusions, per seed.
* **S0 prior (indicative, clean condition):**
  * DINOv2's within-pair accuracy dropped from 0.95 to 0.79 on pairs where the AI image is as sharp as its source; CLIP's dropped only from 1.00 to 0.97.
  * F3 will report whether degradation-aware training changes this, without treating it as a criterion (`reports/SHORTCUT_S0_SMOOTHNESS_REPORT.md`).
* **Discordant-pair accuracy (SD5).** The within-pair accuracy on discordant vs concordant pairs, defined exactly as in S0 using stored measurements, is added as diagnostic **SD5**.

### 7.2 What would indicate reduced smoothness reliance
* SD1 rising towards the clean AUC;
* SD2 falling toward 0;
* SD3 close to the clean AUC.

These are indications only. Matched data are needed for a causal statement.

### 7.3 Mandatory wording rule
* **Allowed:** "improved robustness to the tested degradations", and "measured smoothness reliance decreased / did not decrease (SD1–SD3)".
* **Forbidden:** "shortcut eliminated", "generator evidence demonstrated", "gate passed".

## 8. Reproducibility artefacts (item 13)

* **Per-image predictions** (CSV + NPZ) for every arm, set (S out-of-fold; C, X frozen), condition, class and seed:
  * photo id, generator, condition, crop seed, class;
  * raw logit per head, fused logit, calibrated probability;
  * fold id; threshold used; decision.
* **Selection logs:** per fold and arm, the (view, C) table with inner AUCs.
* **Models:** the fold models' weights hashed into the freeze. Final models are pickled, with the scikit-learn version recorded and a JSON coefficient dump that does not depend on pickle compatibility.
* **Records:** config with canonical sha256; package sha256; input manifest with hashes; `freeze.json` + `.sha256`; `S_results.json`, `verdict.json`, `C_results.json`, `X_results.json`; environment record.
* **Reviewer replay:** a `replay.py` in the package recomputes every reported metric from the per-image files alone. The review will additionally recompute everything with independent code, as for F1/F2.

## 9. Statistical power and criteria simulation (item 14, done before any freezing)

**Tool:** `experiments/f3_design/simulate_f3_criteria.py`. Output: `data/design_sims/aawf_f3_criteria_sim.json` / `.txt` / `.log`.
* **Synthetic Gaussian scores only.** No project data, features or models are read. It is not an F3 run.

### 9.0 Status of the simulation: design evidence only
* **What it is.** The simulation is **design evidence**. It checks whether the proposed rules behave sensibly (false-pass rate, sensitivity to effect size, effect of finite samples and seed clauses) under assumed score models.
* **What it is not.** It is **not** evidence that degradation-aware training works. The "moderate" and "large" effects are assumptions, not estimates.
* **No guarantee.** A pass probability of 0.72–0.91 under a moderate simulated effect **does not guarantee, or predict, real experimental success**. If the real effect is small, absent or harmful, F3 is likely to fail, and that is the intended behaviour of the criteria.
* **Re-run before freezing.** The simulation must be re-run on the final frozen criteria text before the freeze.

**Which criterion clauses the simulation covered:**

| Clause | Simulated? |
|---|---|
| G1: mean Δ min-TPR ≥ 0.10; bootstrap CI lower > 0 (fixed thresholds in the simulated bootstrap); every seed ≥ 0.05 | yes |
| G1: H1 rejected after Holm over H1–H4 (stricter than CI > 0 when H1 has the smallest p: p ≤ 0.0125) | **no**: real power for G1 is somewhat lower than §9.2 shows |
| G2: mean wFPR ≤ 0.10; every seed ≤ 0.125 | yes |
| G2: mean FPR increase over clean ≤ 0.08 (§6.0) | **no**: not part of the simulation. For context, the stored comparator `RF@0.05|ROB05` has a historical mean increase of 0.045 (0.042 / 0.042 / 0.050) |
| G3: clean ΔAUC CI lower ≥ −0.02 | yes |
| Baseline calibration | calibrated to `RF|ROB05` (wFPR 0.062, min-TPR 0.403), **not** to the corrected comparator `RF@0.05|ROB05` (0.056, 0.375). The difference is small, but the simulation must be re-calibrated and re-run, including the two unsimulated clauses, before any freeze |

### 9.1 Model and assumptions

| Element | Setting |
|---|---|
| Sample | 119 photos, 5 grouped outer folds, 3 crop seeds (shared photo effects), 10 K_train + 8 K_unk conditions |
| Scores | photo random effect (ρ 0.8 across conditions and seeds) + condition-specific residual |
| Degradation profile | authentic mean shift under smoothing/resizing (largest at blur 0.8, down 0.5); AI mean loss under noise (largest at noise 4) |
| Baseline (B-RF) calibration | parameters chosen so the synthetic B-RF reproduces the published F2 RF summary: ROB05 wFPR 0.062 / min-TPR 0.403; ROB10 wFPR 0.123 / min-TPR 0.538; AUC 0.945 |
| Two regimes | **exchangeable** (TPR/AUC matched; FPR at its nominal level) and **stressed** (fold-level clustering that reproduces F2's excess wFPR 0.12 at α 0.10; its AUC is too high, 0.98) |
| Treatment (D-RF) | degradation shifts multiplied by (1 − r); clean separation changed by dd; photo effects correlated 0.8 with B-RF (paired design) |
| Scenarios | null (r 0); small (0.25), moderate (0.50) and large (0.75) robustness gains; combined with clean costs |
| Replicates | 600 per scenario and regime (Monte-Carlo SE ≤ 0.02); bootstrap B 400 inside the simulation |

### 9.2 Results (v1 simulation: superseded by §9.5, kept for the record)

**Calibration.** The exchangeable baseline reproduces F2 RF closely:

| Quantity | Synthetic | F2 RF target |
|---|---|---|
| ROB05 wFPR | 0.051 | 0.062 |
| ROB05 min-TPR | 0.378 | 0.403 |
| ROB10 wFPR | 0.103 | 0.123 |
| ROB10 min-TPR | 0.537 | 0.538 |
| AUC | 0.961 | 0.945 |

**Probability of passing** (600 replicates; "PRIMARY" = G1 as specified in §6.2, including the every-seed clause, ∧ G2 ∧ G3).
* Δ min-TPR and ΔAUC are the mean true-effect estimates in each scenario.
* The scenario names in the raw output ("AUC about −0.02 / −0.04") overstate the clean cost. The actual ΔAUC values are shown here.

| Regime | Scenario | Δ min-TPR | ΔAUC | G1 (§6.2) | G1 without every-seed clause | G2 | G3 | G5 (as drafted) | **PRIMARY** |
|---|---|---|---|---|---|---|---|---|---|
| exchangeable | null | −0.001 | 0.000 | **0.04** | 0.05 | 1.00 | 0.90 | 0.16 | **0.04** |
| exchangeable | null + clean cost | −0.088 | −0.010 | 0.00 | 0.00 | 1.00 | 0.33 | 0.01 | 0.00 |
| exchangeable | small gain (r 0.25) | +0.138 | 0.000 | 0.61 | 0.69 | 1.00 | 0.88 | 0.73 | **0.56** |
| exchangeable | moderate gain (r 0.50) | +0.266 | 0.000 | 0.99 | 1.00 | 1.00 | 0.92 | 0.99 | **0.91** |
| exchangeable | large gain (r 0.75) | +0.375 | 0.000 | 1.00 | 1.00 | 1.00 | 0.91 | 1.00 | **0.91** |
| exchangeable | moderate gain + clean cost | +0.215 | −0.006 | 0.93 | 0.96 | 1.00 | 0.59 | 0.91 | 0.56 |
| exchangeable | moderate gain + clean cost | +0.177 | −0.010 | 0.82 | 0.89 | 1.00 | 0.33 | 0.80 | 0.30 |
| exchangeable | large gain + large clean cost | +0.196 | −0.025 | 0.91 | 0.96 | 1.00 | 0.01 | 0.76 | 0.01 |
| stressed | null | +0.006 | 0.000 | **0.05** | **0.08** | 0.83 | 0.97 | 0.18 | **0.05** |
| stressed | null + clean cost | −0.084 | −0.004 | 0.00 | 0.00 | 0.85 | 0.86 | 0.01 | 0.00 |
| stressed | small gain (r 0.25) | +0.098 | 0.000 | 0.39 | 0.49 | 0.85 | 0.98 | 0.49 | **0.34** |
| stressed | moderate gain (r 0.50) | +0.199 | 0.000 | 0.83 | 0.91 | 0.86 | 0.97 | 0.80 | **0.72** |
| stressed | large gain (r 0.75) | +0.295 | 0.000 | 0.99 | 1.00 | 0.90 | 0.97 | 0.88 | **0.87** |
| stressed | moderate gain + clean cost | +0.149 | −0.002 | 0.61 | 0.72 | 0.86 | 0.91 | 0.59 | 0.53 |
| stressed | moderate gain + clean cost | +0.119 | −0.004 | 0.50 | 0.61 | 0.89 | 0.87 | 0.46 | 0.42 |
| stressed | large gain + large clean cost | +0.117 | −0.010 | 0.48 | 0.58 | 0.86 | 0.64 | 0.30 | 0.29 |

For comparison, the F2-style FPR clause "every seed ≤ 0.10" passes 1.00 (exchangeable) but only **0.74–0.80** (stressed), even with real effects.

Runtime: 488 s on the laptop.

### 9.3 Consequences for the criteria (from the v1 simulation; see §9.5)

1. **G1 needs the every-seed clause.**
   * Without it, the false-positive rate under the null is 0.08 in the stressed regime (nominal one-sided 0.025–0.05).
   * The fixed-threshold bootstrap is anti-conservative under fold clustering.
   * With the clause, the null pass rate is **0.04–0.05**.
   * The design therefore keeps the clause **and** requires threshold re-estimation inside the bootstrap, which is more conservative still.
2. **Power is adequate for a moderate effect and low for a small one.**
   * Moderate effect (degradation shifts halved, Δ min-TPR ≈ 0.20–0.27): PRIMARY passes **0.72–0.91**.
   * Small effect (Δ ≈ 0.10–0.14): 0.34–0.56.
   * F3 is sized to detect a practically useful gain, not a marginal one. A NOT SUPPORTED result will not exclude small gains, and the report must say so.
3. **G3 (non-inferiority margin 0.02) is the binding constraint when there is any clean cost.**
   * Pass rate 0.90–0.97 with no cost; 0.59 at ΔAUC −0.006; 0.33 at −0.010; 0.01 at −0.025.
   * With n = 119, a margin below 0.02 would be unworkable. I recommend keeping 0.02 and adding the D-RF-half sensitivity arm.
4. **G2 is safe at α_t 0.05 with the 0.10 limit.**
   * Exchangeable regime: always passes.
   * Stressed regime: wrongly fails 10–17% of the time, through the per-seed 0.125 clause.
   * An "every seed ≤ 0.10" clause would fail 20–26%. It is therefore **not** proposed.
5. **G5 as drafted is too liberal** (null pass 0.16–0.18).
   * Proposed correction, applied in §6.3: K_unk Δ min-TPR ≥ **0.10** with CI lower > 0 and every seed ≥ 0.05, mirroring G1.
   * G5 is secondary and cannot rescue a failed primary in any case.
6. **These simulations must be re-run on the final frozen criteria text before the freeze** (pre-freeze checklist item).

### 9.4 Limitations of the simulation
1. **Gaussian, linear-shift model.** Real score distributions under degradation may be skewed or bimodal.
2. **No full stressed calibration.** The stressed regime reproduces F2's excess FPR but not its AUC (0.98 vs 0.945). The regimes bracket, rather than reproduce, the real data.
3. **Effect sizes are assumptions.** No empirical estimate of r exists, and none can exist before F3 runs.
4. **Bootstrap.** The simulated bootstrap holds thresholds fixed. That is why the design requires threshold re-estimation inside the bootstrap, which is more conservative.
5. **Scope.** LOFO, LOGO and calibration criteria were not simulated. They are secondary and descriptive-with-flags.
6. **Independence assumptions.** Crop seeds are modelled as sharing photo effects with independent residuals. Real crop seeds may be more strongly dependent, which would make the every-seed clauses less informative.
7. **Synthetic only.** No project data entered the simulation. Its calibration used only published F2 summary numbers.

### 9.5 v5 simulation: the authoritative design check of the v4/v5 criteria

**Status.** **Synthetic design evidence only.**
* No project data, features, images or models were used, and nothing here is experimental evidence about degradation-aware training.
* The pass probabilities describe how the **criteria** behave under **assumed** score models. They do not predict the F3 outcome.

**Tool:** `experiments/f3_design/simulate_f3_criteria_v5.py` (v1 script kept unchanged). Output: `data/design_sims/aawf_f3_criteria_sim_v5.json` / `.txt` / `.log`. Runtime 856 s on the laptop CPU.

**Assumptions and procedure:**

| Element | Setting |
|---|---|
| Score model | unchanged from v1 (§9.1): Gaussian scores; a photo random effect (ρ 0.8) shared across conditions and seeds; authentic mean shift under smoothing/resizing; AI mean loss under noise; paired arms with photo-effect correlation κ 0.8; 119 photos; 5 photo-grouped folds; 3 crop seeds |
| Comparator calibration | **corrected comparator `RF@0.05|ROB05`**. Targets: wFPR 0.056, min-TPR 0.375, AUC 0.940, FPR increase 0.045. Grid over (shift, noise loss, separation); chosen: synthetic wFPR 0.051, min-TPR 0.363, AUC 0.957, increase 0.038. The fit is close but not exact: AUC is somewhat higher than F2 |
| Regimes | **exchangeable** (the above); **stressed** (fold-level clustering g = 1.1, separation re-tuned; synthetic wFPR 0.068, min-TPR 0.336). The stressed regime **inflates** FPR beyond the historical comparator, so it is a pessimistic bracket |
| Treatment | degradation shifts × (1 − r), r ∈ {0, 0.25, 0.5, 0.75}; clean separation change dd ∈ {0, −0.15, −0.25, −0.5} |
| Operating point | frozen ROB rule at α 0.05: τ = max_c nextafter(s₍ₖ₊₁₎), k = ⌊0.05·n_train⌋, per outer fold |
| G1 | mean Δ min-TPR ≥ 0.10; photo-bootstrap CI lower > 0; every seed Δ ≥ 0.05. **Bootstrap with ROB05 thresholds re-estimated in every replicate** (B = 400 in the simulation; 2000 in F3). One-sided p₁ = (1 + #{Δ* ≤ 0}) / (B + 1) |
| G1 multiple testing | H2–H4 are not modelled, so Holm is **bracketed**: lower bound requires p₁ ≤ 0.0125 (H1 must pass at α/4); upper bound requires p₁ ≤ 0.05 (all other hypotheses already rejected). The true Holm decision lies between |
| G2 | mean wFPR ≤ 0.10; every seed ≤ 0.125; **mean FPR increase ≤ 0.08** (included) |
| G3 | clean ΔAUC photo-bootstrap CI lower ≥ −0.02 |
| Repetitions and uncertainty | **500 replicates** per scenario and regime (16 cells). Monte-Carlo uncertainty as Wilson 95% intervals on each pass probability (about ±0.04 near 0.5; ≤ 0.02 near 0 or 1) |

**Results** (P = probability that the criterion passes; PRIMARY = G1 (Holm bracket) ∧ G2 (all clauses) ∧ G3; Wilson 95% in brackets):

| Regime | Scenario | true Δ min-TPR | true ΔAUC | G1 (lower–upper) | G2 wFPR clauses | G2 increase clause | G3 | **PRIMARY (lower bound)** | **PRIMARY (upper bound)** |
|---|---|---|---|---|---|---|---|---|---|
| exchangeable | null | −0.001 | +0.000 | 0.00–0.01 | 1.00 | 1.00 | 0.89 | **0.00** [0.00, 0.01] | **0.01** [0.00, 0.02] |
| exchangeable | null + clean cost | −0.086 | −0.011 | 0.00 | 1.00 | 1.00 | 0.28 | 0.00 | 0.00 |
| exchangeable | small gain (r 0.25) | +0.133 | −0.001 | 0.28–0.42 | 1.00 | 1.00 | 0.83 | **0.25** [0.22, 0.29] | **0.37** [0.33, 0.42] |
| exchangeable | moderate gain (r 0.50) | +0.273 | +0.001 | 0.89–0.94 | 1.00 | 1.00 | 0.87 | **0.80** [0.77, 0.84] | **0.83** [0.80, 0.86] |
| exchangeable | large gain (r 0.75) | +0.377 | 0.000 | 1.00 | 1.00 | 1.00 | 0.86 | **0.86** [0.82, 0.88] | **0.86** [0.83, 0.89] |
| exchangeable | moderate gain + small clean cost | +0.211 | −0.007 | 0.65–0.77 | 1.00 | 1.00 | 0.51 | 0.41 | 0.46 |
| exchangeable | moderate gain + clean cost | +0.173 | −0.011 | 0.42–0.58 | 1.00 | 1.00 | 0.25 | 0.17 | 0.20 |
| exchangeable | large gain + large clean cost | +0.194 | −0.028 | 0.46–0.63 | 1.00 | 1.00 | 0.01 | 0.01 | 0.01 |
| stressed | null | −0.004 | 0.000 | 0.00 | 0.87 | 0.79 | 0.96 | **0.00** [0.00, 0.01] | **0.00** [0.00, 0.01] |
| stressed | null + clean cost | −0.077 | −0.005 | 0.00 | 0.85 | 0.78 | 0.79 | 0.00 | 0.00 |
| stressed | small gain (r 0.25) | +0.100 | 0.000 | 0.13–0.22 | 0.85 | 0.78 | 0.96 | **0.10** [0.08, 0.13] | **0.17** [0.14, 0.21] |
| stressed | moderate gain (r 0.50) | +0.200 | 0.000 | 0.63–0.75 | 0.85 | 0.79 | 0.96 | **0.48** [0.44, 0.53] | **0.57** [0.53, 0.62] |
| stressed | large gain (r 0.75) | +0.292 | 0.000 | 0.93–0.96 | 0.85 | 0.81 | 0.96 | **0.70** [0.66, 0.74] | **0.73** [0.69, 0.77] |
| stressed | moderate gain + small clean cost | +0.151 | −0.003 | 0.33–0.45 | 0.88 | 0.82 | 0.86 | 0.25 | 0.34 |
| stressed | moderate gain + clean cost | +0.118 | −0.005 | 0.19–0.29 | 0.87 | 0.80 | 0.80 | 0.13 | 0.19 |
| stressed | large gain + large clean cost | +0.120 | −0.011 | 0.18–0.28 | 0.88 | 0.82 | 0.59 | 0.11 | 0.16 |

**What the v5 simulation shows (about the criteria, not about F3):**
1. **False-pass probability under no effect is ≤ 1–2%** in both regimes (upper Wilson limits 0.02 and 0.01).
   * Re-estimating thresholds inside the bootstrap makes G1 conservative; v1, with fixed thresholds, gave 4–5%.
2. **Power is lower than the v1 simulation suggested:**

   | True effect | Exchangeable | Stressed |
   |---|---|---|
   | moderate (Δ min-TPR about 0.20–0.27) | 0.80–0.83 | 0.48–0.57 |
   | large | 0.86 | 0.70–0.73 |
   | small (Δ about 0.10–0.13) | 0.25–0.37 | 0.10–0.17 |

   F3 is only reliably sensitive to a moderate-to-large gain under favourable (exchangeable) conditions.
3. **The G2 increase clause binds in the stressed regime.** It passes only 0.78–0.82 there (mean increase about 0.06; a tail above 0.08), costing about 15–20 percentage points of power. In the exchangeable regime it never binds.
4. **The Holm requirement costs up to about 0.1 in power** for small and moderate effects (gap between the lower and upper bounds).
5. **G3 is unchanged in behaviour:**
   * with no clean cost: 0.83–0.96;
   * at ΔAUC −0.007: about 0.51;
   * at ΔAUC −0.011: about 0.25;
   * at ΔAUC −0.028: about 0.01.
6. **No change to G1–G3 is proposed.** The lower power is reported for your decision. Possible responses, none of which I recommend adopting without your approval:
   * (a) accept the stated power;
   * (b) relax the G2 per-seed or increase clauses (which would weaken FPR control);
   * (c) increase the evaluation data (not possible without new data).

   **My recommendation is (a):** keep the criteria and state the power in advance, so that a NOT SUPPORTED result is read as "not shown at this power", not as "no effect".


## 10. Resources and runtime (estimates)

| Item | Estimate |
|---|---|
| Compute | CPU only. Free Colab CPU runtime (as for F1/F2), or the laptop |
| Fits (v3) | primary arms about 5,000 logistic-regression fits (2 heads × 5 outer × (selection 32 + nested level-0 out-of-fold 4 × 33) × 3 seeds) on up to about 1,900 × 768 rows; the clean arms are cheaper (about 190 rows). Pooled-selection sensitivity about 5,000. D-LOFO (4 families, recipes re-selected, no reuse) about 10,000; B-LOFO refits only calibration, weights and thresholds. LOGO (3 generators × 2 arms) about 7,000. **Total about 27,000 fits.** Bootstrap with threshold re-estimation: 2000 × arms × seeds (vectorised) |
| Runtime (v3) | laptop benchmark on synthetic data of the same shape: about 0.02–0.05 s per fit; real features with C = 10 may take up to about 1 s. **Expected 2–5 h on Colab CPU** (v2 estimate 1–3 h, before LOFO re-selection and the sensitivity arms), plus about 30–45 min bootstrap. Resumable per arm. Laptop dry run (reduced grid, 1 seed) about 20 min |
| Storage | per-image predictions about 30–60 MB; models and logs < 50 MB; total < 150 MB |
| GPU | none. No image generation |
| People | your review of this design → package + laptop dry run + test suite (about 1 day) → your Colab run → independent validation (about 1 day) |

## 11. Risks

| Risk | Mitigation / how it would show |
|---|---|
| Smoothness cue survives augmentation | SD1–SD3; wording rule §7.3; matched-data pilot |
| Clean AUC drops | G3 non-inferiority; D-RF-half sensitivity |
| Discrete training grid → interpolation only | K_unk (G5) and LOFO (G6); reserved types stay untested and are stated as such |
| Noise-4 AI images are genuinely uninformative | min-TPR may stay low; reported per condition |
| Small n, seed variability | mean-over-seed primaries + seed-stability clauses, power-checked (§9) |
| Garden of forking paths | one primary arm and one operating point, fixed before running; secondary arms can never replace the primary |

## 12. Decisions
* **Taken (2026-11-30):**
  * design direction approved;
  * G1, G2 and G3 retained;
  * primary comparison fixed (§4.1);
  * photo-grouped nested validation, matched degradations, training-only selection and thresholds, and per-seed reporting required.
* **Taken (v2 review, 2026-11-30):**
  * G1–G3 unchanged;
  * G4–G10 kept as proposed secondaries, with clarified definitions (§6.0, §6.3);
  * corrections A1–A9 applied.
* **Still open:** see the approval table in `docs/F3_S1_V3_CHANGE_LOG.md` §3.
  * selection-rule choice (F1 rule for both arms, plus pooled sensitivity);
  * the LOFO/LOGO protocols;
  * the qualifier and wording rules;
  * C and X exploratory only;
  * **separate approval to implement** (package + laptop dry run + tests + delivery report);
  * then a further approval for the Colab run.
