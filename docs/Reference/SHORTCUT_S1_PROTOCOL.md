# Smoothness-matched pilot, Stage S1: protocol v5 (APPROVED IN PRINCIPLE, NOT APPROVED FOR EXECUTION; RECOMMENDED: POSTPONE UNTIL AFTER F3)

**Version 5, 2026-11-30.** v1–v4 are kept unchanged (v1 = S1 section of `docs/SHORTCUT_SMOOTHNESS_MATCHED_PILOT_PROPOSAL.md`; `docs/SHORTCUT_S1_PROTOCOL_v2.md` … `_v4.md`). Change log: `docs/F3_S1_V5_CHANGE_LOG.md`. Review memo: `reports/F3_S1_V5_DESIGN_REVIEW.md`.

**Status and limits:**
* **No image may be generated** until you give a separate execution approval. The recommendation in §11 is to **postpone S1 until F3 is complete**.
* Gate **0.65**; the measured **0.8345 remains a FAIL**. Every S1 result is an **indicative pilot result**: it cannot change the F2 verdict and cannot claim that the existing dataset passes the gate.
* CP2 not approved; Phase 3 not approved; Tier B planning-only.
* **Protected sets:** validation (C), FLUX (X), Tier B and the 28 reserved test photos are never used.

## v4 → v5 changes

| # | Issue raised | Change | Section |
|---|---|---|---|
| W1 | The within-photo regression changes the primary question from matching to an **association** between sharpness and detector scores, and it was not fully specified | Full specification: equation, response and predictor, fixed effects, seed handling, cluster-bootstrap CIs and tests, Holm family, interpretation templates, and an explicit "association, not causation" statement. Q2 is renamed accordingly | §1, §6.3 |
| W2 | The selection probe needs ≥ 20 matched photos, but predicted match rates are very low | A **NOT EVALUABLE** rule (pooled and per generator), never read as absence of selection bias. The probe's role is limited to matched-set analyses. For the regression, which involves no selection, a **co-variation diagnostic** replaces it | §5.2, §6.3.7 |
| W3 | The value of S1 against its cost was not assessed | Value assessment and recommendation: **postpone until after F3**; if reconsidered, start with a small seed-spread pre-pilot | §11 |

## v3 → v4 changes

| # | Issue | Change | Section |
|---|---|---|---|
| S1 | **Paired scoring was asymmetric.** In v3 the final model had trained on F^orig (and A) but not on F^match, so the difference carried in-sample optimism. Measuring that bias (ω) does not remove it | **Out-of-fold paired scoring.** Every image of photo i (F^orig, F^match, all unselected candidates, A) is scored by the **reconstructed F2 outer-fold model whose training excluded photo i and all its variants**. The in-sample final-model scoring and ω are removed | §6 |
| S2 | **Tolerance not justified.** The 25th percentile of authentic–authentic distances (1.94) reflects between-photo content and camera variation, not nuisance. The design calculation shows it accepts candidates that remain **systematically** smoother (predicted residual paired SMD up to −0.36 to −0.45 on mscn_std) | **Balance-calibrated caliper** c = 0.75, fixed before generation from a model-based calibration on stored S data. A post-generation **balance check** (paired SMD ≤ 0.10 for every matching variable) with a fixed label, never re-tuning. A **feasibility warning** is added | §3.3, §5.1 |
| S3 | Matching may be infeasible, which would leave Q2 without data | **Within-photo smoothness-response analysis** using **all** candidates of every photo (no caliper, no selection) becomes the **primary** detector analysis. Matched-pair contrasts become secondary | §6.3 |
| S4 | Selection probe threshold under-defined | Exact target, features, residualisation, validation, a **permutation null**, a minimum sample size and the meaning of 0.60 | §5.2 |

---

## 1. Questions

| ID | Question | Analysis |
|---|---|---|
| **Q1** (primary, feasibility) | With the unchanged F2 configuration, can per-photo seed selection produce a **balanced** matched set (match rate, balance, no selection cue, semantics preserved)? | §5 |
| **Q2** (primary, detector; **association study**) | Among candidates generated from the same photo and prompt, is the candidate's sharpness **associated** with the F2 detectors' **out-of-fold** scores? This is not a causal question | §6.3: within-photo regression, all candidates |
| Q2b (secondary) | For matched photos, does the matched candidate score differently from (a) the photo's unselected candidates and (b) the original F2 image, under the same out-of-fold model? | §6.4 |
| Q3a / Q3b (exploratory) | Do X-SDXL (no downscale) or X-PixArt (40 steps) change Q1/Q2? | §4; separate, never pooled |

## 2. Photos and generators
The 119 S photos (SDXL 46, PixArt 39, SD3.5 34). Code guard: only split "training"; any id in `frozen_test_split.json`, C, X or Tier B lists stops the run.

## 3. Primary arm

### 3.1 Generation (unchanged from v3)
* **Configuration:** F2-identical (repository and commit, scheduler, steps 30 / 20 / 40, guidance 5.0 / 4.5 / 4.5, SDXL bucket + downscale, dtype).
* **Candidates:** **SDXL K = 16; PixArt K = 8; SD3.5 K = 8.** Seeds `int(sha256("aawf_smatch|seed|<coco_id>|<generator>|<k>")[:8], 16)`.
* **Encoding:** E1 with the source's own JPEG tables. **No post-processing.**
* **QC:** F2 QC rules. Failures are kept and logged.

### 3.2 Matching statistics, covariance, distance (unchanged from v3)
* **Variables:** v = (log_lap_var, log_tenengrad, hf_ratio, immerkaer_sigma, mscn_std, log_dct_hf_mean) via the AAWF-F1 `measure()` function (hash-pinned) on the received E1 image.
* **Authentic reference:** recomputed authentic values must equal the stored F1 values (≤ 1e-6).
* **Standardisation:** z on the 119 authentic S photos (ddof 1).
* **Covariance:** Ledoit-Wolf shrinkage on the standardised authentic matrix. Design calculation: δ = 0.043, condition number 58.6. Guard: cond ≤ 10³.
* **Distance:** d(i, k) = √((z_k − z_i^A)ᵀ Σ̂⁻¹ (z_k − z_i^A)) to **its own source**.

### 3.3 Tolerance (caliper): why v3 was replaced, and the v4 rule

**What the distance scales mean** (design calculation, 119 S photos, same Σ̂):

| Distance | 5th | 25th | 50th | 75th | 95th percentile | What it represents |
|---|---|---|---|---|---|---|
| authentic photo vs its own JPEG re-encoding (A1) | 0.001 | 0.005 | 0.009 | 0.017 | 0.038 | **measurement / encoding nuisance**: essentially zero |
| authentic photo vs its own VAE reconstruction (V) | 0.22 | 0.32 | 0.47 | 0.65 | 1.89 | a decoder round trip (a generation-related transformation, not nuisance) |
| authentic vs authentic, **different photos** (7,021 pairs) | 1.19 | **1.94** | 2.67 | 3.55 | 5.41 | **content, scene and camera differences** between photos |
| existing F2 image vs its own source | 1.41 | 2.49 | 3.36 | 4.37 | 5.88 | the current shortcut plus generation variation |

* **Why the v3 rule is inappropriate.** It took the 25th percentile of *between-photo* distances (1.94). Those distances measure how different two unrelated real photos are: content, texture, camera, ISO. They are not nuisance.
* **Why distance alone is not enough.** A candidate at distance 1.94 can still differ from its source by about 1 SD on some variables. What matters for a shortcut is the **direction** of the residual differences, not only their size.
  * Only 12.6% of existing F2 images already fall within 1.94, so the rule is not trivially lax.
  * But the model-based calibration below predicts that candidates accepted at 1.94 remain systematically smoother: mean paired SMD mscn_std −0.36 to −0.45 and log_dct_hf_mean −0.29 to −0.34.
  * In other words, the shortcut survives in the "matched" set.

**v4 rule: balance-calibrated caliper, fixed before generation:**
1. **Target.** Set-level **balance**: the matched-set paired standardised mean difference SMD_j = mean_i(z_{i,k*,j} − z_{i,j}^A) (authentic SD = 1) must satisfy |SMD_j| ≤ **0.10** for all six variables. This is the conventional "negligible imbalance" threshold in matching (Austin 2009; Stuart 2010).
2. **Calibration** (pre-generation, permitted data only):
   * **Candidate model.** Candidates of photo i ~ N(μ_i, f²·Σ_res), where μ_i is the per-generator multivariate regression prediction of z_F from z_A (the content-driven part) and Σ_res is its residual covariance.
   * Σ_res is an upper bound for seed-to-seed spread, because it also contains prompt variation. Scenarios f ∈ {1, 0.5, 0.25}.
   * **Selection** as in §3.4; 400 replicates per (c, f).
   * **Rule:** c = the **largest** value in {0.5, 0.75, 1.0, 1.25, 1.5} whose predicted mean |SMD_j| ≤ 0.10 for every j under the **middle** scenario f = 0.5.
   * **Result: c = 0.75.** At f = 0.5: max |SMD| 0.071 at c = 0.75, 0.114 at c = 1.0. At f = 1, c = 1.0 would also satisfy it (max 0.083). f = 0.25 is shown as a sensitivity.
3. **Fixed after generation.** c is **never** changed after candidates exist.
   * The realised balance (§5.1) labels the matched set "balanced" or "**residually imbalanced**". Every matched analysis carries that label.
   * A descriptive "loose" tier at the v3 value 1.94 may be reported, but it is never called matched or balanced.

**Feasibility warning (model-based, rough, possibly pessimistic or optimistic):** predicted match rates at c = 0.75:

| Generator | f = 1 | f = 0.5 | f = 0.25 |
|---|---|---|---|
| SDXL (K 16) | 2.2% | 1.8% | 0.3% |
| PixArt (K 8) | 0.8% | 0.6% | 0.0% |
| SD3.5 (K 8) | 3.5% | 8.0% | 6.5% |

Even at the loose 1.94, the rates are SDXL 20–48%, PixArt 3–12% and SD3.5 61–69%, and balance still fails.

* **Implication:** with the unchanged configuration, Q1 is **likely to fail**. The primary arm then mainly yields a feasibility result plus the smoothness-response analysis (§6.3), which needs no matching.
* **Model caveat:** the true seed-to-seed spread is unknown until generation, and the model is linear-Gaussian.

### 3.4 Selection (unchanged logic)
* k* = argmin_k d(i, k) over QC-valid candidates (ties → lower k). **Accepted** if d(i, k*) ≤ c = 0.75; otherwise **unmatched**.
* Never used for selection: detector scores, MSCN structure statistics, colour.

## 4. Exploratory configurations (unchanged from v3)

| ID | Configuration | K |
|---|---|---|
| X-SDXL | no downscale; centre-crop to the source size | 16 |
| X-PixArt | 40 steps | 8 |

* SD3.5 has no alternative.
* Same v, Σ̂ and c. Separate tables, never pooled, separate approvals.
* The smoothness-response analysis (§6.3) is run per configuration, never pooled.

## 5. Q1 evaluation (feasibility; indicative)

### 5.1 Match rate, balance, unmatched photos
* **Match rate:** MR_{a,g} = M_{a,g} / N_g, with N_g = all attempted photos of g (46 / 39 / 34; never shrinks; QC failures count). Pooled = Σ M / 119. Wilson 95% CIs.
* **Balance:**
  * paired SMD_j per variable on the matched set, pooled and per generator (when ≥ 10 matched photos), with photo-bootstrap CI;
  * label "balanced" if all |SMD_j| ≤ 0.10, otherwise "residually imbalanced".
* **Indicative feasibility reading:** MR ≥ 0.70 per generator **and** balanced **and** no selection cue (§5.2) **and** semantics within limits.
* **Unmatched photos** (as in v3): each listed with id, generator, number of QC-valid candidates, best d, d/c, reason and source smoothness index. Matched and unmatched sources are compared. Every result states n matched / n attempted.

### 5.2 Selection probe (exact definition)

| Element | Definition |
|---|---|
| Question | does choosing k* change image statistics **other than** the matching variables, beyond what matching on v linearly implies? |
| Unit | matched photos only (accepted k*) |
| Target (label) | y = 1 for the accepted candidate k*; y = 0 for one unselected QC-valid candidate of the same photo |
| Negative choice | the unselected candidate with the smallest `sha256("aawf_smatch|neg|<coco_id>|<k>|<j>")`; 5 pre-specified draws j = 0…4 |
| Input features | 14: the 11 F1 measurements not in v (log_blockiness, dct_ac_zero_frac, resample_peak_rows, resample_peak_cols, mscn_kurt, mscn_h_mean, mscn_v_mean, mscn_d_mean, mscn_h_std, mscn_v_std, mscn_d_std) + gate colour statistics (sat_mean, val_mean, val_std) |
| Residualisation | each feature replaced by its residual from OLS on the 6 standardised matching variables z, fitted **inside each training fold** on that fold's rows (label-free) and applied to the held-out fold. This removes linear dependence on v, which S0 found to be strong (R² 0.91). Non-linear dependence may remain (stated) |
| Model | StandardScaler + LogisticRegression(C = 1, max_iter 2000), the shortcut-probe model |
| Validation | GroupKFold(5) **by photo**: a photo's positive and negative are always in the same fold. Out-of-fold ROC-AUC |
| Statistic | SP = mean over the 5 negative draws of the out-of-fold AUC |
| Null calibration | permutation test: within each photo, the positive/negative labels are swapped at random (999 permutations), and the whole procedure is recomputed. p = (1 + #{SP_perm ≥ SP}) / 1000 |
| Minimum n and NOT EVALUABLE rule | the pooled probe is computed only if **≥ 20** matched photos exist, and a per-generator probe only if that generator has **≥ 15**. Otherwise the result is reported as "**SELECTION PROBE: NOT EVALUABLE (n matched = x < 20)**" (or per generator), and **no** statement about the presence or absence of selection bias is made. A NOT EVALUABLE probe also makes the matched-set analyses (§5.1 balance reading aside, gate probe, Δ1, Δ2) "selection effects not assessable", and they must carry that label |
| Reading | **"selection cue detected"** if SP > 0.60 **and** permutation p < 0.05, in which case the matched set is labelled selection-confounded. Otherwise "no selection cue detected at this sample size": **not** evidence of absence |
| Meaning of 0.60 | a pre-set **minimum effect size of concern**, not a significance threshold. AUC 0.60 corresponds to a standardised separation of about d′ = 0.36. It is below the dataset gate (0.65) because selected and unselected candidates share photo, prompt and generator, so even a modest separable difference would indicate that selection, rather than generation, created a cue. The permutation p protects against reading pilot noise as a cue: at 20–40 matched photos the null spread of SP is about ±0.10 |
| Also reported | the non-residualised probe (descriptive; expected higher through entanglement) |
| Scope | the probe concerns **only** analyses that use the matched subset (Q1 feasibility reading, gate probe on matched pairs, Δ1, Δ2). The primary Q2 regression uses **all** QC-valid candidates and involves **no selection**, so selection bias in this sense does not arise there. Its analogous risk, other image properties co-varying with sharpness across seeds, is described by the co-variation diagnostic (§6.3.7), not by the probe |
| Expected outcome | with the predicted match rates (§3.3), the probe is **likely to be NOT EVALUABLE** |

### 5.3 Other Q1 measures (unchanged from v3)
* gate probe on matched pairs (indicative, partly circular);
* residual-structure probe;
* semantics (caption score, A–F CLIP similarity, COCO categories, QC sheets);
* forensic diagnostics (VAE control, R3-D10-a statistics, R3-D10-b SD3.5-VAE distance).

## 6. Detector scoring: out-of-fold, same model, symmetric

### 6.1 Reconstructed F2 outer-fold models
* **Which models.** Per seed s and outer fold o, the F2 detector models that produced the stored F2 out-of-fold S scores:
  * outer-fold level-0 heads D1/D2/D3;
  * per-detector Platt; RF@0.05 and RF weights; ROB05/ROB10 thresholds.
* **How they are obtained.** Deterministic **re-execution** of the frozen F2 S stage (frozen F2 package, hash-verified, pinned environment as in F3 §6.1).
* **No new training method.** It is the same code, data, folds and salts.
* **Shared with F3.** These are exactly the F3 B-arm models verified by F3 T2. If F3 implementation is approved, S1 reuses them and **no additional fitting** is needed. If not, a minimal reconstruction (F2 S stage only) needs its own approval, because it involves model fitting.
* **Reconstruction gate R-T** (before any candidate is scored):
  * for every S photo i and seed s, the reconstructed fold model of photo i's fold must reproduce the **stored** out-of-fold clean scores of F_i^orig and A_i (`flat_s*.npz`: `scores|R1`, `scores|R2`, `scores|RF@0.05`, `scores|RF`) exactly;
  * the same decision-level fallback as F3 T2 applies;
  * on failure: Q2 is "NOT EVALUABLE" and only Q1 is reported.
* **Preserving the historical evidence:**
  * the stored F2 outputs are only read;
  * reconstructed models are written to a new directory with their own hashes;
  * every S1 detector result is titled "**S1 out-of-fold evaluation with reconstructed F2 fold models, not part of the frozen F2 result**";
  * the frozen F2 verdict and metrics are never recomputed, replaced or re-labelled.

### 6.2 Scoring rule
* **Which model.** Each image belonging to photo i (A_i, F_i^orig, every QC-valid candidate, both arms and configurations) is scored by the **fold-o(i) model**, i.e. the outer fold that holds photo i out.
  * That model's training excluded photo i, its F2 image and all their conditions and seeds.
  * **No image is ever scored by a model that saw its photo.**
* **Features:** clean condition, crop seeds 0–2, views Vg/Vn, via the frozen F1 feature code. Recomputed F^orig features must equal the stored ones (≤ 1e-3, float16 storage).
* **Detectors reported:** CLIP-F2 (R1), DINOv2-F2 (R2), RF@0.05 (primary fused score), RF (reference).
* **Thresholds:** ROB05/ROB10 of fold o(i).

### 6.3 Q2 primary: within-photo association between sharpness and detector score (association study)

**The question changes.** v1–v3 asked whether detectors still separate classes on a **matched** (smoothness-balanced) set. Q2 asks instead whether, **among candidates generated from the same photo and prompt**, a candidate's sharpness is **associated** with the score the detector gives it.
* This is an **association study**. It **cannot show that sharpness causes** changes in detector scores or performance: seeds change composition and content as well as sharpness.

**6.3.1 Units and indices.**
* i = source photo (119; each with its fixed COCO caption, size, JPEG tables, generator and outer fold o(i)).
* k = generation seed, i.e. a QC-valid candidate of photo i in the analysed arm or configuration.
* s = crop seed of the feature extraction (0, 1, 2). The same image is featurised three times with different crops; each s has its own F2 fold models.
* **Eligible photos:** those with ≥ 2 QC-valid candidates. The original F2 image is **excluded** from the primary model (different generation run); it enters only a sensitivity analysis.

**6.3.2 Response and predictor.**
* **Response** y_{iks}: the out-of-fold score of candidate k of photo i from the seed-s fold model o(i) (§6.2).
  * **Primary:** the RF@0.05 fused score (calibrated-logit scale, Z·w).
  * **Secondary:** CLIP-F2 (R1) and DINOv2-F2 (R2) Platt-calibrated logits.
* **Predictor** g_{ik} = (1/6) Σ_j (z_{ikj} − z_{ij}^A): the signed smoothness gap of the candidate relative to its own source, in authentic-SD units (higher = sharper).
  * It is computed on the full received E1 image, so it does not depend on s.
  * The six z variables and their standardisation are those of §3.2.

**6.3.3 Regression equation (primary).**

  y_{iks} = α_{is} + β · g_{ik} + ε_{iks}

* α_{is} is a **photo × crop-seed fixed effect**. It absorbs everything constant within a photo and crop seed: source photo, prompt or caption, image size, JPEG tables, generator and configuration, fold model o(i), and the crop.
* β is therefore estimated **only from variation between seeds of the same photo and prompt**.
* **Estimation:** OLS on within-(i, s) demeaned data, stacked over s = 0, 1, 2. Per-seed estimates β_s, fitted separately for each s, are also reported (mandatory).
* **Scaled effect:** β × (median existing F2 gap), the score change associated with the typical current sharpness deficit.

**6.3.4 Seed handling.**
* **Generation seeds** are the replication units that create within-photo variation in g.
* **Crop seeds** are repeated measurements of the same candidate. They are handled by α_{is} and by clustering inference at the **photo** level: all candidates and all crop seeds of a photo are resampled together.
* No seed is selected or dropped after the fact.

**6.3.5 Confidence intervals and tests.**
* **CI:** photo-cluster bootstrap with B = 2000 (`default_rng(0)`); percentile 95% CI for β.
* **Test of H_Q2: β = 0** (two-sided): p = 2·min{(1 + #{β*_b ≤ 0}) / (B + 1), (1 + #{β*_b ≥ 0}) / (B + 1)}.
* **Secondary check:** cluster-robust (CR2) standard error with Satterthwaite degrees of freedom. Reported, not used for decisions.
* **Sample size:** the number of eligible photos and candidates per generator.
* **Power is not established.** The within-photo spread of g is unknown until candidates exist. A wide CI is reported as **inconclusive**, never as "no association".

**6.3.6 Multiple testing.**

| Family | Hypotheses | Correction |
|---|---|---|
| **Primary** (one test) | β(RF@0.05), primary arm, generators pooled | none, α 0.05 two-sided |
| **Secondary** | β(R1) pooled; β(R2) pooled; β(RF@0.05) per generator (SDXL, PixArt, SD3.5) | **Holm** over these 5, α 0.05 |
| **Descriptive only** (CIs, no tests) | exploratory configurations X-SDXL and X-PixArt (separate models, never pooled); per-seed β_s; sensitivity analyses (6.3.8) | — |

**6.3.7 Co-variation diagnostic** (what else changes with sharpness across seeds; replaces the selection probe for Q2):
* within-photo Spearman correlations, pooled over photos after within-photo ranking, between g_{ik} and each of:
  * the 14 non-matching statistics of §5.2 (raw and residualised on z);
  * the CLIP caption score;
  * the A–F CLIP image similarity.
* Reported with photo-bootstrap CIs.
* **Reading:** large co-variation means β cannot be attributed to sharpness rather than to the co-varying properties.

**6.3.8 Sensitivity analyses (descriptive):**
* (a) adding the caption score and A–F similarity as within-photo covariates;
* (b) adding g² (non-linearity);
* (c) including the original F2 image with a run indicator;
* (d) photos with ≥ 4 valid candidates only;
* (e) the six standardised variables entered separately, instead of g, in one within-photo model.

**6.3.9 Interpretation rules** (fixed wording; never causal):
* **β < 0, CI excluding 0:** "Among candidates generated from the same photo and prompt, a candidate that was 1 authentic-SD sharper received on average a [|β|] lower out-of-fold [detector] score (95% CI [a, b]). This is an association; it does not show that sharpness causes the score change. Seed-driven differences in composition or content that co-vary with sharpness (§6.3.7) may contribute."
* **β > 0, CI excluding 0:** the same template, with "higher".
* **CI including 0 and narrow** (both limits within ±0.25 × |the stored F2 out-of-fold mean A-vs-F score difference|): "No within-prompt association of practical size was detected." This is not evidence that the detector is independent of sharpness in general.
* **CI including 0 and wide:** "Inconclusive."
* **Statements that are always forbidden:** "sharpness causes …", "the detector relies on sharpness" as a proven fact, "the shortcut is eliminated", "the gate is passed".

### 6.4 Q2b secondary: matched-pair contrasts (matched photos only; all out-of-fold, same model)
* **Δ1_i** = f(F_i^match) − mean_k f(F_{ik}^unselected).
  * Same photo, same generation run and software, same model.
  * Isolates the effect of **selecting** for smoothness among otherwise exchangeable seeds.
* **Δ2_i** = f(F_i^match) − f(F_i^orig).
  * Ties to the historical F2 image.
  * Confounded by generation run, software version and the particular original seed. **Secondary to Δ1.**
* **Reporting:** per seed, mean over seeds, photo-bootstrap CI, per generator (when ≥ 10 matched photos), with the balance label of §5.1.
* **Context, same models:** AUC and TPR at the fold thresholds for A vs F^match and A vs F^orig on the same matched photos.

### 6.5 What was removed from v3, and why
* **Removed:** final-model in-sample scoring and the ω optimism diagnostic. Measuring in-sample optimism does not remove it.
* **Not done:** subtracting ω from a score would mix out-of-fold and final-model scores.
* **Out-of-fold scoring removes the asymmetry by construction.** Every compared image is unseen by its model.

## 7. Preservation and hash records (as in v3, extended)
1. **Before generation:** `s1_freeze.json` with photo list, seeds, K, configurations, v, μ_A, σ_A, Σ̂, δ, **c = 0.75 and its calibration record**, QC rules, probe definitions and readings; plus its sha256.
2. **For every candidate (valid or failed):** files, metadata, statistics, d(i, k); append-only selection log; hash manifest **before** any detector is applied.
3. **Reconstructed fold models:** stored with hashes and the R-T gate report, in a new directory; never overwriting F2 outputs.
4. **Scoring outputs:** per-image out-of-fold scores with the model id (seed, fold), a second manifest; nothing deleted or overwritten; read-only import with hash verification.

## 8. Confounding analysis (updated)

| Source | Risk | Control |
|---|---|---|
| Candidate selection | atypical generations | selection probe with a permutation null; selected-vs-unselected semantics; Δ1 uses unselected candidates of the same run |
| Photo-side selection | only some sources match, possibly very few (§3.3) | n matched / n attempted; matched vs unmatched comparison; Q2 primary uses **all** photos |
| Matching variables | circularity; entanglement; over-matching | gate labelled partly circular; residualised probe; MSCN structure and colour unmatched |
| Residual imbalance | the matched set may stay systematically smoother | balance check with a fixed label (§5.1); caliper calibrated for balance |
| Generator settings (X-SDXL, X-PixArt) | change more than detail | separate, never pooled |
| Generation run / software (Δ2) | F^orig was generated in Run 3; candidates in S1 | Δ1 (same run) primary among the contrasts; Δ2 secondary |
| Seed-driven composition change (§6.3) | sharper seeds may also differ in content | within-photo design; caption and similarity covariates; reading limited to "within-prompt association" |
| Detector training membership | **removed**: every image is scored by a model that excluded its photo | §6.2 |
| Development reuse | S used by six experiments | indicative label |

## 9. Resources

| Item | Primary arm | X-SDXL | X-PixArt |
|---|---|---|---|
| T4 generation + overheads | about 7.5 h | about 5.5–7.5 h | about 1 h |
| Storage | about 1.8–2.2 GB | about 1.2–1.6 GB | about 0.3 GB |
| CPU: statistics, selection, probes (999 permutations) | < 1.5 h | < 0.5 h | < 0.3 h |
| CPU: features for all candidates (clean, 3 seeds, 2 views) | about 2–4 h (1,320 candidates + 119 original F2 images) | about 1.5–2.5 h | about 0.5 h |
| CPU: fold-model reconstruction | **0** if F3 B-arm models (T2-verified) exist; otherwise the F2 S stage, about 1–2 h | — | — |

## 10. Before any execution
1. Your review of v4.
2. Your decisions in the review memo §5, including the dependency on F3 implementation for the fold models.
3. Freeze (`s1_freeze.json`), package, laptop dry run (statistics, covariance, caliper, selection and probe logic on stored data; **no generation, no model fitting**), delivery report.
4. **Separate execution approval** for the primary arm and, independently, for each exploratory configuration.

## 11. Value assessment and recommendation

| Objective | What it can deliver | Expected yield (model-based) | Scientific value |
|---|---|---|---|
| **Original matching objective (Q1, Δ1/Δ2)** | a smoothness-balanced matched set; detector separation on balanced pairs; a gate probe on matched pairs (indicative, partly circular) | at c = 0.75, about 2% SDXL, about 1% PixArt and 4–8% SD3.5 matched, i.e. roughly **1–4 matched photos** in total. Balance, the selection probe and Δ1/Δ2 would be **NOT EVALUABLE** | **low**: mainly a documented feasibility failure of seed selection under the F2 configuration |
| **Revised regression objective (Q2)** | a within-prompt association between sharpness and out-of-fold detector scores for CLIP, DINOv2 and the fusion, using all about 1,320 candidates | does not depend on matching. Power is unknown (depends on the within-photo spread of sharpness across seeds) | **moderate**: it complements S0 (whose matched subsets were cross-photo and content-uncontrolled) with prompt-controlled evidence, but it is associational and does not test the gate |
| **Cost** | about 7.5 T4 h generation (+ about 5.5–7.5 h and about 1 h for the exploratory configurations), about 2 GB storage, 2–4 h CPU features. Fold models are free only if the F3 B-arm exists | — | moderate in absolute terms; meaningful opportunity cost against F3 and Tier B planning |

**Recommendation: postpone S1 until AAWF-F3 is complete. Do not execute it now.**

1. **Dependency.** Out-of-fold scoring needs the reconstructed F2 fold models. These are exactly F3's T2-verified B-arm models. Running S1 first would need a separate reconstruction step with its own fitting approval.
2. **F3 outcome changes what S1 should ask:**
   * If F3 shows a degradation-robustness gain, the most valuable S1 question becomes whether the **degradation-trained** models' scores depend less on within-prompt sharpness. S1 can then score the F3 D-arm fold models too, at no extra generation cost.
   * If F3 fails, S1's value is purely mechanistic (moderate), and its cost should be weighed against Tier B planning.
3. **The matching objective alone does not justify the GPU time** under the current predictions.
4. **If S1 is reconsidered after F3**, first run a small **seed-spread pre-pilot**: K = 4 candidates for 10 photos per generator, about 0.6 T4 h, separate approval. It would measure the within-photo spread of sharpness across seeds, which determines both the regression's power and the match rates. Then decide on the full S1 (or a reduced, regression-first S1, e.g. K = 8 for every generator, about 5 T4 h) with a power estimate in hand.
