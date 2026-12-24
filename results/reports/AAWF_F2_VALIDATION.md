# AAWF-F2 robustness-constrained fusion: technical and scientific validation

**Reviewed 2026-11-29.** The run's output folder `data/incoming/aawf_fusion_p2/` (81 files) was used read-only; it is hash-identical before and after the review.

* **Frozen verdict: NOT FEASIBLE** ("within the tested methods, detectors, grids and data; not a proof of impossibility").
  * It was recomputed independently from the saved predictions and matches exactly.
  * No threshold, weight, criterion or verdict rule was changed.
* **Status:** exploratory pilot on development data. The 119 training photos have influenced earlier design decisions.
* **Out of scope:** this verdict approves nothing. CP2 and Phase 3 are not approved, no deployment is implied, and the F2 dataset gate stays at **0.65**.

Supporting files:
* **Review record:** `data/colab_runs/aawf_f2_review/`
  * `review_record.json`: per-file hashes and checks;
  * `independent_recomputation.txt` / `.json`;
  * `cx_replay.txt` / `.json`;
  * `results_tables.md`;
  * `results_digest.json`.
* **Integrity log:** `data/colab_runs/p2_review_integrity.txt`.
* **Review code:** `experiments/review_p2/`. It is new and read-only; no experiment code was changed.
* **Figures:** `reports/figures/p2_validation/f2_*.png`.

---

## 0. Summary

1. **Technical verification: everything passes.**
   * **Package and config:** the run used the approved package `027a427e…8703` and config `ec927882…e164`, on Colab CPU (`laptop_dryrun: false`).
   * **Freeze:** `freeze.json` (sha `58d48ede…`) was locked at 2026-11-27 15:06:23 UTC, before any validation, FLUX or TGIF data were loaded. Its manifest (12 S files, 3 final models, S_results, verdict) verifies.
   * **Stage 0:** F1 level-0 reproduced exactly (max |diff| 0.0 in all seeds).
   * **Stages:** S, C, X, E (TGIF, 80 images) and the report all completed.
   * **Inputs:** the 226 F1 input hashes and 33 R3-D9 hashes match the earlier review records.
2. **Independent reproduction is exact.**
   * **S:** all 75,346 stored metric values per seed were recomputed with separate code, for 3 seeds. That covers 311 arms × K_train/K_unk × per-condition values, including all 14 key-arm bootstrap CIs.
   * **Everything else on S:** P1–P8, H1–H4 + Holm, attribution, calibration, selective metrics, estimator leakage and the verdict also match, with **0 mismatches**.
   * **C and X:** F2 stored only aggregate metrics here. I replayed the frozen models on the stored features (no fitting) and recomputed the metrics independently: 2,662 values × 3 seeds × 2 sets, **0 mismatches**.
3. **What worked: robust thresholding roughly halves F1's worst-condition false-positive rate** (mean of 3 seeds):
   * worst-condition FPR (wFPR): 0.216 for F1-M5 at the F1 operating point vs **0.123** for the robust fixed fusion RF, at a TPR cost of 0.795 → 0.754;
   * fusion keeps the clean-image advantage: AUC 0.945–0.948 vs 0.879 for DINOv2 alone and 0.934 for CLIP alone.
4. **What failed:**
   * **No method met P1** (worst-condition FPR ≤ 0.10, FPR increase ≤ 0.10, worst AUC ≥ 0.75, lowest-condition TPR ≥ 0.50) **in all three seeds**. Five arms met P1 in seed 1; none did in seeds 0 or 2.
   * **The trade-off is two-sided:**
     * blur σ 0.8 drives the false positives (worst FPR condition in every fused arm-seed);
     * Gaussian noise σ 4 drives the missed AI images (worst TPR condition in every fused arm-seed).
     * The conservative α 0.05 point gives wFPR 0.062 but a lowest-condition TPR of only 0.403.
5. **Adaptive weighting is not supported.**
   * RA − RF TPR is +0.013 / −0.002 / +0.005 by seed. The P3 requirement (≥ +0.03) was not met in any seed.
   * The H1 p-value is 1.0 at its maximum over seeds.
   * Even the oracle (true condition known) adds at most +0.012 TPR over RA.
   * This is failure to show superiority, **not** evidence of equivalence.
6. **The condition estimator cannot be both leak-free and accurate.**
   * The estimators that pass the selection gate (E3 in 12 of 15 outer folds, E4 in the remaining 3) give a pooled evaluation leakage of 0.650 [0.589, 0.706], which passes the P6 leakage clause.
   * But its cell accuracy is 0.43 (P6 needs 0.70).
   * The accurate estimators (E1, E2, E4: 0.73–0.90) leak at 0.63–0.88.
7. **Calibration and uncertainty fail (P7, P8).**
   * Pooled ECE is fine (0.03–0.05), but per-condition ECE reaches 0.15 (blur 0.8).
   * The risk-controlling rule decides only 20–34% of images (P8 needs 70%), even though its selective accuracy is 0.96–0.99.
8. **Second looks (exploratory) are worse than S.**
   * Validation (28 photos): RF wFPR 0.262 and lowest-condition TPR 0.39.
   * FLUX (55 images): RF AUC 0.905 but wFPR 0.182.
   * TGIF spliced sd2 (sp) edits are at chance (AUC 0.51); full-regeneration sd2 (fr) reaches 0.67 with TPR ≤ 0.07.
9. **Root cause (analysis, not a new experiment).** The verdict has three causes:
   * **(a) A genuine smoothing/noise trade-off.** CLIP and the fused scores move under blur; AI detection collapses under strong noise.
   * **(b) Seed-level instability of the robust threshold.** RF wFPR is 0.151 / 0.084 / 0.134.
   * **(c) A strict frozen criterion.**
     * A synthetic check of the frozen ROB rule shows that even an **ideal, exchangeable detector** keeps the held-out worst-of-10-conditions FPR ≤ 0.10 in only **26–41% of seeds** at α 0.10, against 100% at α 0.05.
     * This is the same finite-sample issue that the R3-D10-b erratum corrected before execution. F2's criteria were frozen before that analysis existed.
     * **This explains part of the failure, but not all of it**:
       * the observed wFPR values (up to 0.20 for RA, 0.27 for RT) exceed the ideal-detector 95th percentile (0.11–0.12);
       * the α 0.05 operating points fail on TPR.
     * The verdict stands.

---

## 1. Technical verification (62/62 checks PASS, `p2_review_integrity.txt`)

| Check | Result |
|---|---|
| Config | `config.json` content equals the frozen code configuration; canonical sha `ec9278820b23…e164`; `config.sha256` matches |
| Package | `027a427e3e012ec5d8414704ec6af079af3be10c8b6f24cbce938af34f448703` (`/content/drive/MyDrive/AAWF/aawf_f2_package.zip`); laptop copy still hash-identical |
| Environment | Colab CPU: Python 3.13.18, scikit-learn 1.6.1, numpy 2.4.6; `laptop_dryrun: false` |
| Freeze | `freeze.sha256` = sha(`freeze.json`) = `58d48ede7c5d98e1ff4737a5a367b47567d332ba3ea659368502024265809861`. Locked 2026-11-27 15:06:23 UTC, before C/X/E. 12 S files, 3 final models, `S_results.json` and `verdict.json` all verify. The report's embedded freeze is identical |
| Stage 0 | exact reproduction of AAWF-F1: level-0 max |diff| 0.0, F1 fused M4/M5/M6 max |diff| 0.0, all seeds; `S/zout_s*` byte-identical to F1's |
| Inputs | `inputs_verified`: 226 AAWF-F1 files = F1 review record; 33 R3-D9 files = R3-D9 review record; run 3 and run 2 archives verified on Colab |
| Completeness | S (3 seeds × 5 outer folds, 119 photos), C (28 photos, 3 seeds), X (55 FLUX, 3 seeds), E (80 TGIF: 40 sd2-fr + 40 sd2-sp; `E_failed` null), `f2_report.json`, `AAWF_F2_REPORT.md` |
| Adaptive evaluable | every outer fold of every seed had an eligible estimator (`adaptive_ok` true), so the verdict carries no "NOT EVALUABLE" prefix |
| Leakage-safe folds | every photo is in exactly one outer fold, in every seed |
| Decisions | for every arm with a stored per-fold ROB10 threshold, `decision == (score ≥ fold threshold)` for every row |
| Estimator cells | stored predicted cells equal the posterior argmax; true cells equal the frozen priority rule (smoothing > noise > jpeg) |
| Preserved evidence | all earlier packages (v10, R3-D8, R3-D9, F1, R3-D10-a, F2, R3-D10-b v1 and v2) and notebooks are hash-identical; `data/incoming/{aawf_fusion_p1, r3d10a_lowlevel, r3d9_aligned, r3d8_mitigation, run3_validation}` all match their review records |
| Incoming folder untouched | `verify_integrity.py --after`: all 754 files across both folders hash-identical to the snapshot taken before the review |

### 1.1 Independent reproduction

| What | How | Result |
|---|---|---|
| S metrics, every arm (311) | new code (`reproduce_f2.py`): mid-rank Mann-Whitney AUC, sklearn AP, Wilson, per-condition FPR/TPR, wFPR, max increase, worst AUC, min TPR, K_unk | **0 mismatches** in 75,346 values per seed |
| Bootstrap CIs and p-values | config-specified photo bootstrap (B 2000, seed 0) with a re-implemented weighted AUC; one-sided p | identical CIs; H1–H4 identical; Holm identical |
| Criteria P1–P8 and verdict | re-implemented from the frozen config text (not from the package) | identical; same 29 failed criteria; same verdict |
| Leakage (P6) | grouped out-of-fold logistic regression on posteriors (clean A vs F), bootstrap CI | 0.6495 [0.5887, 0.7057], identical |
| Calibration (P7), selective (P8) | equal-count 10-bin ECE, Brier; risk-controlling and Mondrian conformal rates | identical |
| C and X | frozen-inference replay (stored features + frozen models, no fitting; laptop sklearn 1.9.1 loading 1.6.1 pickles) + independent metrics | **0 mismatches**, 2,662 values × 3 seeds × 2 sets |
| E (TGIF) | not replayed: the photo-to-variant mapping is not stored in the output; illustration only, no criterion | – |

---

## 2. Methods compared (S, 119 photos, mean of 3 seeds; min–max in `results_tables.md`)

All arms use the ROB α 0.10 threshold unless named otherwise:
* **wFPR** = worst FPR over the 10 training conditions (held-out);
* **inc** = the largest FPR increase over clean;
* **K_unk** = 8 unseen conditions.

| Arm | AUC | TPR | wFPR | max inc. | worst AUC | min-cond. TPR | K_unk wFPR | K_unk min TPR |
|---|---|---|---|---|---|---|---|---|
| CLIP-F2 alone (R1) | 0.934 | 0.625 | 0.163 | 0.154 | 0.895 | 0.328 | 0.151 | 0.381 |
| **DINOv2-F2 alone (R2)** | 0.879 | 0.679 | **0.095** | **0.014** | 0.869 | 0.588 | 0.095 | 0.605 |
| aligned CLIP alone (R3) | 0.737 | 0.167 | 0.090 | 0.062 | 0.646 | 0.112 | 0.109 | 0.135 |
| F1 fusion, F1 threshold (F1-M5 OP1) | 0.948 | 0.795 | 0.216 | 0.196 | 0.922 | 0.557 | 0.221 | 0.619 |
| F1 fusion, pooled α 0.10 | 0.948 | 0.865 | 0.325 | 0.286 | 0.922 | 0.675 | 0.319 | 0.756 |
| threshold-only RT (F1-M5, ROB) | 0.948 | 0.726 | 0.157 | 0.148 | 0.922 | 0.451 | 0.154 | 0.535 |
| F1-M5 simplex (F1M5S) | 0.947 | 0.741 | 0.168 | 0.160 | 0.920 | 0.465 | 0.176 | 0.546 |
| **robust fixed RF** | 0.945 | 0.754 | **0.123** | 0.104 | 0.926 | 0.538 | 0.118 | 0.597 |
| robust adaptive RA | 0.946 | 0.759 | 0.140 | 0.121 | 0.928 | 0.543 | 0.134 | 0.613 |
| Group-DRO fixed | 0.948 | 0.753 | 0.143 | 0.126 | 0.925 | 0.524 | 0.143 | 0.583 |
| Group-DRO adaptive | 0.947 | 0.753 | 0.143 | 0.123 | 0.925 | 0.521 | 0.140 | 0.588 |
| DINOv2-anchored AN | 0.943 | 0.738 | 0.120 | 0.104 | 0.918 | 0.515 | 0.112 | 0.597 |
| oracle OR (diagnostic) | 0.944 | 0.765 | 0.120 | 0.092 | 0.926 | 0.552 | 0.115 | 0.616 |
| RF, per-cell thresholds | 0.945 | 0.787 | 0.123 | 0.090 | 0.926 | **0.661** | 0.120 | 0.698 |
| RF, conservative α 0.05 | 0.945 | 0.614 | **0.062** | 0.053 | 0.926 | 0.403 | 0.056 | 0.473 |
| RA + aligned CLIP (D1, D2, D3) | 0.943 | 0.736 | 0.118 | 0.095 | 0.924 | 0.535 | 0.118 | 0.588 |

**Reading the table:**
* **Fusion vs single detectors.** Fusion keeps AUC about 0.07 above DINOv2 alone and about 0.01 above CLIP alone.
* **Robust thresholds.** They move the operating point toward low false positives; RF has the lowest wFPR among the fused arms.
* **DINOv2 alone is the most condition-stable detector:**
  * max FPR increase 0.014, with FPR flat at about 0.08 in every condition;
  * but it is the weakest at separating AI from authentic (AUC 0.879, TPR 0.68).
* **Per-cell thresholds** recover TPR in the hard conditions (min TPR 0.66) without lowering wFPR.

### 2.1 Where the errors are (mean of 3 seeds; full table in `results_tables.md`)

Figure: `reports/figures/p2_validation/f2_per_condition_fpr.png`.

**Held-out FPR by condition:**

| Condition | CLIP | DINOv2 | F1-M5 OP1 | RT | RF | RA |
|---|---|---|---|---|---|---|
| clean | 0.008 | 0.081 | 0.020 | 0.008 | 0.020 | 0.020 |
| blur 0.4 | 0.008 | 0.087 | 0.028 | 0.014 | 0.031 | 0.036 |
| **blur 0.8** | **0.162** | 0.081 | **0.215** | **0.154** | **0.123** | **0.140** |
| jpeg 60 / 80 | 0.014 / 0.008 | 0.095 / 0.090 | 0.036 / 0.028 | 0.014 / 0.014 | 0.020 / 0.020 | 0.017 / 0.022 |
| down 0.5 / 0.75 | 0.076 / 0.073 | 0.076 / 0.081 | 0.123 / 0.112 | 0.070 / 0.078 | 0.067 / 0.064 | 0.073 / 0.073 |
| noise 2 / 4 | 0.006 / 0.003 | 0.070 / 0.062 | 0.014 / 0.006 | 0.006 / 0.003 | 0.014 / 0.011 | 0.011 / 0.011 |

**TPR collapses under noise σ 4** for every CLIP-containing arm: it is the worst TPR condition in every fused arm-seed.

### 2.2 Feasibility picture

Figure: `f2_feasibility_wfpr_vs_mintpr.png`.

* P1 needs every seed.
* Seed 1 meets P1 for RF, RA, AN, RF-cell and RA-cell.
* Seeds 0 and 2 meet it for no arm.
* RF's wFPR is 0.151 / 0.084 / 0.134 by seed; RA's is 0.202 / 0.092 / 0.126.

---

## 3. Frozen acceptance criteria (every seed required; values per seed in `results_tables.md`)

| Criterion | What it requires | Result | Decisive values |
|---|---|---|---|
| **P1** robust on K_train (RA, RF, DRO-F, AN, RT, DRO-A, RF-cell, RA-cell, RT-cell) | wFPR ≤ 0.10, max inc. ≤ 0.10, worst AUC ≥ 0.75, min TPR ≥ 0.50 | **FAIL (all 9 arms)** | met only in seed 1 (RF, RA, AN, RF-cell, RA-cell). Seed 0: wFPR 0.15–0.27. Seed 2: wFPR 0.11–0.13 and/or min TPR < 0.50 |
| **P2** robust on unseen K_unk | wFPR ≤ 0.15, worst AUC ≥ 0.75, min TPR ≥ 0.50 | **FAIL (all)** | passes seeds 1 and 2 for most arms; **seed 0 wFPR 0.16–0.27** |
| **P3** adaptive beats fixed (RA vs RF) | TPR gain ≥ 0.03, wFPR excess CI upper ≤ 0.02, AUC diff CI lower ≥ −0.01, Holm H1 | **FAIL** | gain +0.013 / −0.002 / +0.005; seed 0 wFPR excess CI [0.017, 0.092]; H1 p 1.0 |
| **P4** robust fixed beats F1 fixed (wFPR) | wFPR ≤ F1-OP1 wFPR − 0.05, CI upper < 0 | FAIL (RF, DRO-F, AN) | passes seeds 0 and 2. Seed 1: F1-OP1 itself was low (0.118) |
| **P5** fusion beats the DINOv2 anchor (TPR) | TPR(RF) − TPR(R2) ≥ 0.05 | FAIL (RF, DRO-F, AN) | passes seeds 0 and 1 (+0.06, +0.13); seed 2 +0.030 |
| **P6** estimator | leakage ≤ 0.70, CI upper ≤ 0.75, cell accuracy ≥ 0.70 per class, gap ≤ 0.10, swap loss ≤ 0.02 | **FAIL** | leakage **passes** (0.650 [0.589, 0.706]); cell accuracy **0.43 / 0.44** fails; swap loss −0.003 / +0.002 / +0.008 |
| **P7** calibration (RA) | pooled ECE ≤ 0.05, max-condition ECE ≤ 0.10, Brier ≤ RF + 0.005 | **FAIL** | pooled 0.031 / 0.044 / 0.048 ✓; max-condition **0.151 / 0.110 / 0.110** (blur 0.8 / up 1.5) ✗ |
| **P8** uncertainty (RA, RF) | decision coverage ≥ 0.70, selective acc ≥ 0.95, inconclusive ≤ 0.30, class rejection ≤ 0.40, conformal coverage ≥ 0.87 | **FAIL** | risk-controlling decides only **0.20–0.34**; selective accuracy 0.96–0.99 ✓; conformal coverage 0.88–0.95 ✓ |

**Hypotheses** (one-sided paired photo bootstrap; p = max over seeds; Holm over 4):

| Hypothesis | p per seed | p (max) | Holm p | Rejected? |
|---|---|---|---|---|
| H1 TPR(RA) > TPR(RF) | 0.048 / 1.0 / 0.210 | 1.0 | 1.0 | no |
| H2 wFPR(RF) < wFPR(F1-M5 OP1) | 0.0005 / 0.020 / 0.018 | 0.020 | 0.080 | no |
| H3 TPR(RF) > TPR(DINOv2) | 0.0025 / 0.0005 / 0.104 | 0.104 | 0.209 | no |
| H4 evaluation leakage < 0.70 | 0.039 (same estimator in every seed) | 0.039 | 0.118 | no |

**Verdict logic** (frozen rules, in order):

| Rule | Outcome |
|---|---|
| ROBUST ADAPTIVE SUPPORTED | needs P6, P1(RA), P2(RA), P3: no |
| THRESHOLD-ONLY SUFFICIENT | needs P1(RT), P2(RT): no |
| ROBUST FIXED SUFFICIENT | needs P1 and P2 and (P4 or P5) for RF, DRO-F or AN: no |
| PARTIAL | needs P1 for any fused arm, or P3: no |
| Result | **NOT FEASIBLE** (within the tested methods, detectors, grids and data; not a proof of impossibility) |

The P7/P8 qualifier applies: **no claim of reliable calibration or uncertainty handling**.

---

## 4. Does adaptive weighting help?

**No statistically supported improvement.**

| Seed | TPR gain RA − RF [95% CI] | wFPR change [CI] | AUC change [CI] | Oracle − RA (TPR / wFPR) |
|---|---|---|---|---|
| 0 | +0.013 [−0.001, +0.030] | **+0.050 [+0.017, +0.092]** (worse) | +0.011 [+0.002, +0.022] | +0.000 / −0.042 |
| 1 | −0.002 [−0.005, 0.000] | +0.008 [0.000, +0.025] | −0.002 [−0.005, −0.000] | +0.006 / −0.008 |
| 2 | +0.005 [−0.005, +0.017] | −0.008 [−0.025, 0.000] | −0.005 [−0.010, −0.001] | +0.012 / −0.009 |

Figure: `f2_adaptive_vs_fixed.png`.

* **No consistent gain.** The effect changes sign across seeds, and in seed 0 adaptivity *worsens* wFPR.
* **Small ceiling.** The oracle gap is at most 0.012 TPR, so in this configuration a perfect condition estimator would barely help. This is configuration-specific and not an equivalence claim.
* **Consistent with F1.** AAWF-F1 also showed no measurable adaptive effect.

---

## 5. Condition-estimator leakage

Figure: `f2_estimator_leakage_vs_accuracy.png`. Table: `results_tables.md`.

| Variant | Inner-fold leakage | Cell accuracy (AI / authentic) | Selected |
|---|---|---|---|
| E1 (all 17 measurements) | 0.72–0.75 | 0.80–0.83 | never: leaks |
| E2 (authentic-trained) | 0.79–0.88 | 0.73–0.76 | never: leaks |
| E3 (screened) | **0.59–0.63** | **0.32–0.35** | **12 of 15 outer folds** (folds 0, 1, 3, 4 of every seed) |
| E4 (blur-difference) | 0.63–0.70 | 0.84–0.87 (AI) / 0.90–0.92 (authentic) | **fold 2 of every seed** (leakage 0.626, the only fold where it passes the 0.65 gate) |

**Evaluation-level figures** (pooled out-of-fold posteriors of the selected estimators):
* leakage 0.650 [0.589, 0.706];
* cell accuracy 0.43;
* most rows are predicted "smoothing" (confusion tables in `S_results.json`).

**Interpretation:**
* The measurements that identify a degradation are the ones that also separate AI from authentic images (smoothness, high-frequency energy). This is the same cue behind the F2 dataset gate failure (0.8345 > 0.65).
* Removing them removes the estimator's ability to see the condition.
* So in this data, **condition-adaptive fusion cannot be both leak-free and informed**.
* **Swap loss is ≤ 0.008**, so there is no evidence that the fusion exploits whatever leakage remains.

---

## 6. Second looks (exploratory; frozen models; nothing tuned)

| Set | Arm | AUC | TPR | wFPR | Lowest-condition TPR | Clean FPR |
|---|---|---|---|---|---|---|
| C validation (28) | RF | 0.895 | 0.691 | 0.262 | 0.393 | 0.095 |
| C | RA | 0.894 | 0.693 | 0.262 | 0.417 | 0.107 |
| C | DINOv2 alone | 0.844 | 0.573 | 0.191 | 0.512 | 0.179 |
| X FLUX (55) | RF | 0.905 | 0.616 | 0.182 | 0.358 | 0.030 |
| X | RA | 0.904 | 0.613 | 0.182 | 0.358 | 0.036 |
| X | DINOv2 alone | 0.871 | 0.524 | **0.091** | 0.430 | 0.073 |

**What the second looks show:**
* **Validation.** Separation transfers (AUC 0.89), but threshold-level robustness does not: wFPR is 0.26 on 28 photos (FPR resolution 3.6 points).
* **FLUX.** A generator never seen in training is separated at AUC 0.90. DINOv2 alone again has the lowest wFPR.
* **TGIF (E, illustration only):**
  * sd2-sp (spliced) is at chance (AUC 0.51) for every method;
  * sd2-fr reaches 0.59–0.71 with TPR ≤ 0.07.
  * Global scores do not detect local AI edits; no partial-edit claim is made.

---

## 7. Root-cause analysis

1. **Smoothing shifts authentic CLIP-based scores toward "AI"; noise hides AI images.**
   * This replicates the F1 root cause (CLIP's authentic logit moves by +3 to +4.4 under smoothing).
   * Blur σ 0.8 is the worst FPR condition for every CLIP-containing arm; noise σ 4 is the worst TPR condition.
   * One operating point cannot serve both. The Pareto table confirms it: no α in {0.05 … 0.15} gives mean wFPR ≤ 0.10 together with lowest-condition TPR ≥ 0.50 for RF, RA or AN.
2. **The robust threshold is unstable across level-0 seeds.**
   * The same photos give RF wFPR 0.151 / 0.084 / 0.134.
   * ROB10 = the maximum over 10 per-condition 90th percentiles, each estimated from about 95 inner out-of-fold scores. Small shifts in the blur-0.8 tail move it.
3. **The frozen P1 criterion is statistically strict.** This is analysis of the rule, not of data (`rob10_rule_simulation` in the digest):

   | ROB α | Cross-condition correlation | P(held-out wFPR ≤ 0.10), one seed | Mean wFPR | 95th percentile |
   |---|---|---|---|---|
   | 0.10 | 0.5 / 0.8 / 0.95 | **0.41 / 0.33 / 0.26** | 0.099–0.101 | 0.109–0.118 |
   | 0.05 | 0.5 / 0.8 / 0.95 | 1.00 / 1.00 / 1.00 | 0.048–0.050 | 0.059 |

   * **Setup:** a synthetic ideal detector with exchangeable authentic scores, 119 photos, 5 grouped folds, k = ⌊α·n⌋.
   * **What it shows:** an ideal detector at α 0.10 already fails P1's FPR clause in more than half of the seeds, before any real distribution shift. Requiring all three seeds compounds this.
   * **What it does not show:** that the failure is only noise:
     * seed 0 RA (0.202) and RT (0.269) exceed the ideal 95th percentile by far;
     * validation (0.26) and FLUX (0.18) are worse;
     * the α 0.05 arm fails on TPR instead.
   * **Lesson for future designs:** check the power of each criterion by simulation before freezing. R3-D10-b's erratum did this; F2 was frozen before that analysis existed.
4. **The leak-accuracy conflict** (§5) explains why the adaptive arms behave like fixed fusion: the estimator they receive is close to uninformative.
5. **Data limits:**
   * 119 photos (FPR resolution 0.8 points per condition, but strongly seed-dependent);
   * all 119 are development data;
   * validation has 28 photos, so its FPRs have wide intervals.

---

## 8. Scientific verdict and what may be claimed

* **Verdict:** **NOT FEASIBLE** (within the tested methods, detectors, grids and data; not a proof of impossibility). Exploratory, development data.
* **May be claimed (exploratory):**
  * on S, robust condition-wise thresholding of the fused CLIP + DINOv2 scores reduces the worst-condition FPR from about 0.22 (F1 operating point) to about 0.12, at a cost of about 0.04 TPR. This is not significant after Holm (H2 p_Holm 0.080);
  * fusion keeps the clean AUC advantage over single detectors;
  * DINOv2-F2 is the most condition-stable single detector.
* **May not be claimed:**
  * that any method meets the robustness criteria;
  * that adaptive weighting helps, or that it is equivalent to fixed weighting;
  * reliable calibration or uncertainty;
  * partial-edit detection;
  * any deployment readiness.
