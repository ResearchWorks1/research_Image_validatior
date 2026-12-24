# AAWF-F2: robustness-constrained adaptive weighted fusion. DESIGN v1, for review

* **Status:** PROPOSED. Not implemented, not executed.
* **Prepared:** 2026-11-26.
* **Priority:** primary AAWF investigation.
* **Unchanged:** CP2 NOT APPROVED; Phase 3 NOT APPROVED; the F2 gate stays 0.65; blockchain deferred.
* **No new images, no new feature extraction.** F2 reuses the verified AAWF-F1 feature files read-only (hash-checked against `data/colab_runs/aawf_f1_review/review_record.json`).
* **Independent of R3-D10-b**, which is design-only and is not integrated into F2.

## 0. Status of the data (explicit)
* **The 119 training photos (S) have influenced design decisions.** That includes R3-D8, R3-D9, F1, the root-cause diagnostics, and the very motivation for F2 (blur-shifted CLIP, threshold concentration).
  * F2 results on S are therefore **exploratory development evidence**, not confirmation, however carefully nested.
  * Confirmation requires the independent data of §9.
* **The 28 validation photos (C) and FLUX (X)** have been evaluated several times. In F2 they are only reported as labelled exploratory second looks; never used for fitting, selection or tuning.
* **The 28 test candidates (T)** stay untouched (loader guard). The reserved conditions (blur σ ≥ 1.0, WebP, social chains) stay reserved.

## 1. What F1 established (motivation; from `results/reports/AAWF_F1_ROOT_CAUSE_ANALYSIS.md`)
| Finding | Status |
|---|---|
| CLIP-F2's authentic scores shift +3.0 to +4.4 logits under blur and downscaling; DINOv2's do not move (≤ 0.15) | confirmed, post-hoc |
| CLIP's calibrated logits are 4–5× larger, so a linear fusion follows CLIP | confirmed |
| The pooled 5% threshold concentrates false positives (blur σ 0.8 = 34%) | confirmed |
| Within each condition, the fused ranking beats DINOv2 (retrospective TPR 0.74 vs 0.59 at a per-condition 5% FPR under blur) | retrospective only |
| The condition estimator leaks authenticity (0.832) and recognises blur poorly | confirmed |
| No measurable benefit from adaptive weights, oracle or q̂ in F1's configuration | tested configuration only; equivalence not tested |
| Aligned CLIP shows no measurable added value in global fusion | post-hoc |

F1's objective was average log-loss with a pooled threshold, which never asked for worst-condition reliability. **F2 asks for it explicitly, and separates the effects of objective, threshold rule and adaptivity.**

## 2. Inputs
* **Detectors:** D1 CLIP-F2, D2 DINOv2-F2, D3 aligned CLIP (R3-D9 recipes).
  * Level-0 out-of-fold scores are produced exactly as in F1: recipe re-selected inside folds, same deterministic sha256 folds, same code.
  * **Stage 0 check:** the reproduced outer-fold level-0 scores must equal F1's stored `S/zout_s<seed>.npz` (max |diff| ≤ 1e-9). This proves identical inputs and procedures.
* **Calibration:** per-detector Platt on inner out-of-fold scores (as in F1). Variants with per-cell Platt are listed in §3.
* **Conditions:** F1's K_train (10, fitted) and K_unk (8, never fitted), same definitions. Image types A and F; A1 and V are not used.
* **Base detector set (pre-registered a priori):** **{D1, D2}**. D3 enters only as a branch ablation (§3, block B5). This choice was made on post-hoc S evidence and is declared as such.

## 3. Methods and the factorial structure
**Design principle:** every robust method is defined by three separable factors, so that no improvement is attributed to adaptivity when it comes from the objective or the threshold.

| Factor | Levels |
|---|---|
| **O, objective** | LL = F1 log-loss; NP = Neyman–Pearson worst-condition-FPR constraint; DRO = Group DRO over conditions |
| **W, weights** | FIX = one weight vector; ADA = one weight vector per estimated cell g(x) |
| **T, threshold rule** | POOL = F1 pooled 5%; ROB = one global threshold chosen so that the *worst* training condition meets FPR ≤ α; CELL = one threshold per estimated cell |

### 3.1 Compared methods
**References (from F1, re-fitted in the F2 nested procedure with identical inputs):**
| ID | Method | O / W / T |
|---|---|---|
| R1 | CLIP-F2 alone | — / — / POOL and ROB |
| R2 | DINOv2-F2 alone | — / — / POOL and ROB |
| R3 | aligned CLIP alone | — / — / POOL and ROB |
| F1-M4 | equal-weight fusion | — / FIX / POOL |
| F1-M5 | optimised fixed fusion | LL / FIX / POOL |
| F1-M6 | adaptive fusion | LL / ADA (F1 gate) / POOL |

**New:**
| ID | Method | O / W / T | Role |
|---|---|---|---|
| **RT** | robust-threshold-only baseline: F1-M5 scores unchanged + robust threshold | LL / FIX / ROB | isolates the **threshold** effect |
| RT-cell | F1-M5 scores + per-cell thresholds | LL / FIX / CELL | threshold-only, cell-wise |
| **RF** | **robustness-constrained fixed fusion** | NP / FIX / ROB | **main comparator** |
| **RA** | **robustness-constrained adaptive fusion** | NP / ADA / ROB | **main method** |
| RF-cell | RF + per-cell thresholds | NP / FIX / CELL | secondary |
| RA-cell | RA + per-cell thresholds | NP / ADA / CELL | secondary |
| DRO-F | Group DRO fixed fusion | DRO / FIX / ROB | minimax / worst-group comparator |
| DRO-A | Group DRO adaptive fusion | DRO / ADA / ROB | secondary |
| AN | DINOv2-anchored fusion | NP / FIX / ROB | robustness-anchor candidate |
| **OR** | **oracle RA**: true condition family instead of ĝ(x) | NP / ADA (true) / ROB | **diagnostic only** |
| OR-cell | oracle RA-cell | NP / ADA (true) / CELL | diagnostic only |

**Main comparison:** **RA vs RF.** Same objective (NP), same threshold rule (ROB), same detectors, folds, rows and bootstrap resamples. The only difference is whether the weights depend on the estimated cell.

**Attribution decomposition** (all on identical rows):

| Contrast | Effect isolated |
|---|---|
| RT − F1-M5 | threshold rule |
| RF − RT | objective (with fixed weights) |
| RA − RF | adaptivity |
| RA-cell − RA | cell-wise thresholds on top |
| OR − RA | cost of condition estimation |

### 3.2 Mathematical formulation
**Scores and folds:**
* zₖ(x) are the calibrated logits of detector k ∈ 𝒦 (𝒦 = {1, 2} base; {1, 2, 3} for the ablation).
* Training rows (inner out-of-fold, K_train): authentic set 𝒜_c and AI set ℱ_c for each condition c.
* Estimated cell ĝ(x) ∈ 𝒢 = {clean, smoothing, jpeg, noise} (§4). "smoothing" merges blur, downscale and upscale, which all shift CLIP in the same direction.

**Fused score:** f_w(x) = Σₖ wₖ zₖ(x), with w on the simplex Δ (wₖ ≥ 0, Σ wₖ = 1).
* Weights are normalised here, unlike F1 (see F1 errata item 2), because the threshold absorbs scale.
* ADA: f(x) = Σₖ w_{ĝ(x),k} zₖ(x), with one w_g ∈ Δ per cell.

**Robust threshold (ROB):**

  τ_α(w) = max over c ∈ K_train of q_{1−α}( { f_w(x) : x ∈ 𝒜_c } )

That is, the smallest common threshold at which **every** training condition has empirical authentic FPR ≤ α. Quantiles are numpy "higher", so the constraint holds exactly on training rows.

**CELL threshold:** τ_g = max over conditions c of the inner-out-of-fold authentic quantile among rows with ĝ = g. Each cell meets FPR ≤ α *by true condition* within the cell.

**NP objective (RF, RA)**, a Neyman–Pearson problem with the worst-condition FPR as the constraint:

  maximise over w (or {w_g}): TPR_pool(w) = (1/|ℱ|) Σ_{x∈ℱ} 1[f_w(x) ≥ τ_α(w)]

  subject to FPR_c(w, τ_α(w)) ≤ α for all c ∈ K_train (satisfied by construction of τ_α)

* **Tie-break:** higher min_c TPR_c, then higher pooled AUC, then larger w₂ (the DINOv2 anchor).
* **Solver:**
  * FIX: exhaustive grid over the simplex, step 0.01 (101 points for 2 detectors; 5,151 for 3).
  * ADA: block-coordinate ascent. Start every w_g at the RF solution; for each cell g in turn, grid-search w_g with the others fixed and τ recomputed jointly; 5 sweeps or until no change; deterministic cell order.

  Exact, transparent and cheap: two or three detectors.
* **Regularisation for ADA:** a cell's weights may differ from the RF weights only if they improve TPR_pool by ≥ 0.5 percentage points on the inner rows (otherwise RF weights are kept). This is a pre-registered guard against fitting noise with 95 photos.

**DRO objective (DRO-F, DRO-A):**

  minimise over w: max over c ∈ K_train of ℓ_c(w), where ℓ_c = mean log-loss of σ(a·f_w + b) on condition c's rows

* Solved by the online Group DRO update (exponentiated-gradient weights over conditions, step η ∈ {0.01, 0.1} by inner CV; Sagawa et al. 2020) on the calibrated fused logit.
* Then the ROB threshold.

**AN (DINOv2-anchored):** f(x) = w₂ z₂(x) + w₁ · min(z₁(x), z₂(x) + κ), with κ ∈ {0, 1, 2, 4}.
* CLIP's evidence is capped at κ logits above DINOv2's, so a CLIP-only alarm cannot fire alone.
* (w, κ) by the NP objective; κ = ∞ reduces to RF.

**Operating levels α:**
* **α = 0.10** is the primary pre-registered operating point.
* α ∈ {0.05, 0.075, 0.125, 0.15} is a Pareto sweep (reported, never selected on).

**Calibration for probability outputs (A6-type metrics):**
* the fused score is Platt-calibrated on inner out-of-fold rows, pooled ("-p") and per cell ("-c");
* both are reported, and the calibrator never changes the decision threshold.

**Selective classification:** two procedures, both fitted on inner out-of-fold rows only, with abstention by cell.
1. **Mondrian conformal** (F1 procedure, by class × ĝ cell, α_conf = 0.10).
2. **Risk-controlling abstention** (Bates et al. 2021; Angelopoulos et al., Learn-then-Test): choose the largest decision band such that the upper confidence bound on the selective error is ≤ 0.05, using a binomial bound per cell. That targets selective accuracy ≥ 0.95 directly while maximising coverage.

### 3.3 Branch ablation (item 9)
Every NP and DRO method is run on {D1, D2} (base), {D1, D2, D3}, {D2, D3} and {D1, D3}. The contribution of D3 = Δ(TPR at ROB, AUC, wFPR) between {D1, D2, D3} and {D1, D2}, paired, with bootstrap CI.

## 4. Class-independent degradation estimation (items 7–8)
Cells 𝒢 = {clean, smoothing, jpeg, noise}. Combined conditions take the cell of the highest posterior; a "smoothing + X" combination counts as correct if ĝ = smoothing.

**Four pre-registered estimator variants** (inputs: F1's 17 label-free measurements, already stored):

| ID | Variant |
|---|---|
| E1 | F1 estimator, families merged (blur + resample → smoothing); trained on A and F |
| E2 | as E1, trained on **authentic images only** (labels = applied condition) |
| E3 | **leakage-screened features:** inside each training fold, drop measurements whose clean-A-vs-clean-F grouped AUC exceeds 0.60 (no data outside the fold) |
| E4 | **self-referenced (differential) measurements:** each measurement is also computed on the received image after a fixed internal operator (Gaussian σ 0.6, a feature operator, not a test condition), and the ratio is used. The intrinsic smoothness of the content cancels partly |

**Selection rule** (inner CV, training folds only):
* among variants with inner-fold leakage AUC ≤ 0.65 (stricter than the 0.70 criterion, to leave margin), choose the highest macro cell accuracy, balanced over authentic and AI;
* if no variant qualifies, **ADA methods are reported as "not evaluable without leakage"** and only FIX / ROB methods are assessed. This is a pre-registered outcome, not a failure to be fixed afterwards.

**Reported:**
* leakage AUC (outer-fold out-of-fold) with bootstrap CI;
* per-class cell accuracy and confusion;
* the swap test (as F1) for RA;
* the class-dependence of ĝ(x) on clean images.

## 5. Experimental matrix
| Block | Content | Data | Seeds | Role |
|---|---|---|---|---|
| B0 | stage 0: level-0 reproduction vs F1 `zout`; input hashes; fold assertions | S | 0–2 | must pass |
| B1 | estimator variants E1–E4, selection, leakage | S nested | image-level | P6 |
| B2 | all methods in §3.1 at α = 0.10, base {D1, D2} | S nested, K_train | 0–2 | P1, P3–P5 |
| B3 | same on K_unk (never fitted) | S nested | 0–2 | P2 |
| B4 | Pareto sweep α ∈ {0.05, 0.075, 0.10, 0.125, 0.15}: (pooled AUC, pooled TPR, min_c TPR, wFPR) per method | S nested | 0–2 | feasibility |
| B5 | branch ablation (§3.3) | S nested | 0–2 | D3 contribution |
| B6 | calibration (-p, -c) and selective classification (conformal, risk-controlling) | S nested | 0–2 | P7, P8 |
| B7 | frozen final models → C (28), labelled second look | C | 0–2 | exploratory |
| B8 | frozen final models → FLUX (55) | X | 0–2 | exploratory |
| B9 | TGIF sd2 global scores (illustration; no partial-edit claim) | E | 0–2 | exploratory |

**Nesting** (as F1, all training-only):
* outer 5-fold;
* inner 4-fold for calibration, estimator selection, the NP / DRO solutions, thresholds and conformal or risk bounds;
* level-0 recipe re-selection inside folds.

All images and conditions of a photo share its fold. **Write-once freeze** before C, X and E.

## 6. Proposed acceptance criteria (exact numbers, for your approval; not frozen)
All on S nested out-of-fold at **α = 0.10**; **every seed 0, 1, 2 must pass**. CI = photo-bootstrap 95%, B = 2000.

| ID | Criterion | Exact rule |
|---|---|---|
| **P1** robustness (K_train) | for method m | wFPR ≤ **0.10**; max FPR increase vs clean ≤ **0.10**; worst-condition AUC ≥ **0.75**; min condition TPR ≥ **0.50** |
| **P2** unknown and combined (K_unk) | for method m | wFPR ≤ **0.15**; worst-condition AUC ≥ **0.75**; min condition TPR ≥ **0.50** |
| **P3 (main)** adaptivity | RA vs RF | pooled TPR(RA) − TPR(RF) ≥ **0.03**, H1 Holm-rejected; **and** non-inferiority: CI upper of wFPR(RA) − wFPR(RF) ≤ **0.02**; CI lower of AUC(RA) − AUC(RF) ≥ **−0.010** |
| **P4** robust fixed beats F1 fixed | RF vs F1-M5 (POOL) | wFPR(RF) ≤ wFPR(F1-M5) − **0.05** with CI upper of the difference < 0 (H2) |
| **P5** fusion beats the robust single anchor | RF vs R2-ROB | pooled TPR(RF) − TPR(R2-ROB) ≥ **0.05** (H3), both at ROB α 0.10 |
| **P6** estimator | the selected estimator | outer out-of-fold leakage AUC ≤ **0.70** (point) with CI upper ≤ **0.75**; macro cell accuracy ≥ **0.70** on authentic and on AI separately, gap ≤ **0.10**; RA swap loss (pooled TPR) ≤ **0.02** |
| P7 calibration (qualifying) | RA-c and RF-c | ECE ≤ **0.05** pooled and ≤ **0.10** per condition |
| P8 selective (qualifying) | RA and RF, risk-controlling abstention | selective accuracy ≥ **0.95**, decision coverage ≥ **0.70**, per-class rejection ≤ **0.40**; conformal coverage ≥ **0.87** per class (Mondrian variant) |

**Feasibility rule** (pre-registered; addresses "do not weaken after evaluation"):
* B4 reports the Pareto frontier for every method.
* If no method satisfies P1 at α = 0.10 on every seed, the report states **"P1 INFEASIBLE with these detectors on these data"**, and gives the best achievable (wFPR, min-TPR, AUC) triple. No criterion is altered.
* If P8's two targets cannot be met jointly, it is reported as infeasible in the same way.

### 6.1 Hypotheses (one-sided paired photo bootstrap; p = max over seeds; Holm over 4, α 0.05)
| ID | Hypothesis |
|---|---|
| **H1 (main)** | TPR_pool(RA) > TPR_pool(RF) at ROB α 0.10 |
| H2 | wFPR(RF) < wFPR(F1-M5) |
| H3 | TPR_pool(RF) > TPR_pool(R2-ROB) |
| H4 | leakage AUC(selected estimator) < 0.70 (statistic 0.70 − AUC_b) |

### 6.2 Verdict rules (applied in order)
1. **ROBUST ADAPTIVE FUSION SUPPORTED (exploratory, development data):** P1, P2, P3, P6 pass for RA.
2. **ROBUST FIXED FUSION SUFFICIENT (adaptivity not shown):** rule 1 fails; P1 and P2 pass for RF (or DRO-F or AN, named), and P4 or P5 holds.
3. **THRESHOLD-ONLY SUFFICIENT:** rules 1–2 fail; P1 and P2 pass for RT.
4. **PARTIAL:** P1 passes for at least one fused method on every seed, but rules 1–3 fail.
5. **NOT FEASIBLE / NOT SUPPORTED:** no fused method meets P1. The Pareto frontier and best triple are reported.

**Qualifiers:**
* P7 and P8 failures → no claim of reliable calibration or uncertainty;
* every verdict is labelled **exploratory (development data)** until confirmed on independent data (§9).

**Every report states:**
* the attribution decomposition (§3.1);
* the oracle gap (OR − RA), labelled configuration-specific;
* "failure to show superiority is not equivalence".

## 7. Metrics
Per method, per condition and pooled (K_train, K_unk), at ROB α 0.10 and at the Pareto α values:
* ROC-AUC, PR-AUC, balanced accuracy;
* TPR and **absolute** FPR (Wilson and bootstrap CIs), FPR increase, wFPR, worst AUC, min TPR;
* exact TP / FN / FP / TN;
* ECE, Brier, log-loss;
* conformal coverage, decision coverage, selective accuracy, per-class rejection (counts and CIs);
* learned weights per cell (with bootstrap CIs) and κ for AN;
* the estimator diagnostics of §4.

## 8. Runtime and storage (estimates; no feature extraction)
| Part | Estimate |
|---|---|
| Stage 0 and level-0 nested re-run (as F1) | 20–40 min |
| NP grids and coordinate ascent (FIX: 101–5,151 points; ADA: 4 cells × 5 sweeps; × folds × seeds × 4 detector sets × 5 α) | 20–40 min |
| DRO (small gradient problems) | 5 min |
| Estimator variants E1–E4 (E4 needs the 17 measurements on σ 0.6 operator images: about 30 k images × 20 ms) | 10–15 min |
| Bootstrap and conformal / risk bounds | 20–30 min |
| C, X, E second looks | 10 min |
| **Total (Colab CPU)** | **about 1.5–2.5 h** (resumable) |

| Resource | Estimate |
|---|---|
| RAM | < 4 GB |
| Drive | < 100 MB new output in `phase2_store/aawf_fusion_p2/` |
| GPU | none |
| Laptop | tests and a smoke run on F1's stored features (cheap; no model downloads) |

**E4 note:** E4 requires decoding the stored images again and applying the operator, which is CPU work on existing images; no image is saved. If you prefer zero image processing, E4 can be dropped before freezing.

## 9. Independent evaluation dataset plan (needed for any confirmatory claim)
| Tier | Data | Status and role | Size and power |
|---|---|---|---|
| **A** | **28 frozen test candidates** (SD3.5 13, PixArt 11, **SDXL only 4**; all with A, V, F triplets; verified from the manifests) | untouched; **one** pre-registered confirmatory use, after F2 (and optionally D10-b) are frozen and approved; then retired | small and unbalanced: FPR resolution 3.6 points; Wilson upper bound 0.12 at 0/28 and 0.18 at 1/28. It can detect gross failures, not confirm a 10% target |
| **B** | **fresh COCO photos** never used in any split or TGIF exposure; F2 + VAE generated with the frozen Run 3 pipeline (same recipes, E1) | needs your approval for **new generation** (GPU, evaluation-only, not CP2 training data); pre-registered before generation; never used for development | **≥ 200 photos** across 3 generators (+ FLUX held out). At n = 200 authentic per condition, an observed FPR of 0.07 has a Wilson upper bound of 0.114; at n = 300, 0.105 (computed). Planned: about 1.5–2.5 T4 hours, 1–2 GB Drive |
| **C** | external public real / AI sets (licence-checked; e.g. the SuSy test sets already used in Phase 1) | exploratory domain-shift tests only | as available |
| **R** | reserved conditions (blur σ ≥ 1.0, WebP, social chains) | applied **only** in the final Tier A / B test | — |
| **L** | partial-edit test data for the future local head (TGIF test split, reserved SDXL-fr / PS-sp unexposed photos) | later; not part of F2 | — |

## 10. Literature
Standard references; not re-checked online in this session unless marked.

| Topic | Reference |
|---|---|
| Neyman–Pearson classification (FPR-constrained learning) | Scott & Nowak, *A Neyman–Pearson approach to statistical learning*, IEEE TIT 2005; Tong, Feng, Li, *Neyman–Pearson classification algorithms and NP ROC*, Science Advances 2018 |
| Rate-constrained training | Cotter et al., *Training well-generalizing classifiers for fairness metrics and other data-dependent constraints*, ICML 2019 |
| Worst-group optimisation | Sagawa, Koh, Hashimoto, Liang, *Distributionally Robust Neural Networks for Group Shifts* (Group DRO), ICLR 2020; Duchi & Namkoong, *Learning models with uniform performance via DRO*, Annals of Statistics 2021 |
| Group-specific thresholds equalising error rates | Hardt, Price, Srebro, *Equality of Opportunity in Supervised Learning*, NeurIPS 2016 (the analogue of equalising authentic FPR across degradation conditions) |
| Quality-dependent fusion and class-independent quality | Kittler, Poh et al., SPIE 2007 and Poh et al. benchmark (checked online 2026-11-26, see F1 design); Kryszczuk & Drygajlo, *Q-stack: class-independent quality measures*, 2007 |
| Dynamic selection / reliability | Cruz, Sabourin, Cavalcanti, Information Fusion 2018 (checked) |
| Classic combination rules and vetoes | Kittler et al., *On combining classifiers*, TPAMI 1998 |
| Calibration under shift | Ovadia et al., *Can you trust your model's uncertainty?*, NeurIPS 2019 |
| Selective classification and risk control | Geifman & El-Yaniv, NeurIPS 2017; Bates, Angelopoulos, Lei, Malik, Jordan, *Distribution-free, risk-controlling prediction sets*, JACM 2021; Angelopoulos et al., *Learn then Test*, 2021 |
| Conformal under shift | Tibshirani et al., NeurIPS 2019 |
| Ensemble diversity | Kuncheva & Whitaker, Machine Learning 2003 |
| Robustness of AI-image detectors to post-processing | Corvi et al. ICASSP 2023; Cozzolino et al. CVPRW 2024; Rajan et al. ICLR 2025 (checked earlier) |

## 11. Limitations (declared in advance)
* **Development data:** 119 photos that have shaped the design, so results on them are exploratory.
* **Resolution:** 119 authentic images per condition give constraint estimates of about 0.8-point resolution, and inner folds about 1.1 points.
* **Overfitting risk:** the NP and ADA solutions can overfit the inner folds. The ADA guard and the outer evaluation mitigate this but do not remove it.
* **Conditions:** K_unk contains only approved-family variants.
* **Detectors:** frozen linear models, two trained on gate-failing F2 data.
* **Scope:** global detection only.

## 12. Final corrections (approved 2026-11-26) and FROZEN SPECIFICATION
This section supersedes §3–§6 wherever they differ. The frozen config is `experiments/aawf_f2/aawf_f2/resources/config.json`; its hash is in the delivery note.

### 12.1 Thresholds (finite-sample, ties, training folds only)
**Decision rule:** AI if f(x) ≥ τ.

**Per-condition rule at level α** (Q(1−α); **α = 0.10 ↔ the 90th percentile**):
* For the n_c authentic training scores of condition c, sorted descending s₍₁₎ ≥ … ≥ s₍ₙ₎, let k = ⌊α·n_c⌋.
* τ_c = nextafter(s₍ₖ₊₁₎, +∞): the smallest representable value strictly above the (k+1)-th largest score.
* At most k authentic training images are flagged, so FPR_c ≤ α holds **exactly** on training rows. **Ties are resolved conservatively:** values equal to s₍ₖ₊₁₎ are never flagged.

| Rule | Definition |
|---|---|
| **ROB10 (primary)** | τ = max_c τ_c(α = 0.10) over K_train |
| **ROB05 (conservative comparison)** | the same rule at α = 0.05 (95th percentile), applied to the **same** weights solved at α = 0.10 (a pure threshold change) |
| **POOL10** | the same finite-sample rule on all K_train authentic rows pooled |
| **CELL10** | for each estimated cell g, τ_g = max over true conditions c of τ_c computed on authentic rows with ĝ = g (conditions with < 10 such rows use the cell-pooled rule). A cell with no rows uses ROB10 |
| F1-OP1 | F1's original rule (pooled numpy-linear 95th percentile); used only for the F1 reference reproduction |

**All thresholds are computed from inner out-of-fold (cross-fitted) fused scores of the outer-fold training photos.**

### 12.2 Exact objectives
Notation: zₖ are Platt-calibrated logits; w ∈ Δ (the simplex); f_w = Σₖ wₖ zₖ.

**NP (RF; RA per cell):**

  maximise TPR_pool(w) at τ_ROB(w; α)

* TPR_pool is measured on K_train AI rows; the constraint FPR_c ≤ α for all c ∈ K_train holds by construction of τ_ROB.
* **Lexicographic tie-break:** (1) TPR_pool, (2) min_c TPR_c, (3) pooled AUC, (4) larger DINOv2 weight, (5) grid order.

**Solvers (discrete-grid optimum, not a continuous optimum):**
* Two detectors: simplex grid step 0.01 (101 points).
* Three detectors (branch ablations): step 0.02 (1,326 points; chosen for runtime).
* RA: block-coordinate ascent over cells in the fixed order clean → smoothing → jpeg → noise, at most 5 sweeps, each cell searched over the same grid with τ recomputed jointly.
* **Guard:** a cell keeps the RF weights unless its best candidate raises TPR_pool by ≥ 0.005 over keeping them.
* The reported optimum is the best point **on the grid**. Continuous optima may differ by up to the grid resolution; this is documented, not corrected.

**F1-M5S (simplex-constrained F1 objective; isolates weight normalisation):**

  minimise over w ∈ Δ (grid) and s > 0, b of the condition-equal, class-balanced mean log-loss of σ(s·f_w + b)

(s, b) by unregularised logistic regression on f_w.

**DRO-F (exact minimax objective):**

  minimise over w ∈ Δ and (s, b) of max_{c ∈ K_train} ℓ_c(w, s, b), where ℓ_c = class-balanced mean log-loss on condition c's rows

* Solved by grid over w (step 0.01); for each w, (s, b) by Nelder–Mead on the exact max, deterministic start at the logistic solution.
* This is the objective Group DRO targets (Sagawa et al. 2020), solved deterministically instead of with the online exponentiated-gradient algorithm.

**DRO-A:** per-cell weights by coordinate descent on max_c ℓ_c with (s, b) fixed at the DRO-F solution, followed by one final (s, b) refit. Same cell order and sweep limit as RA.

**AN (DINOv2 anchor, exact constraint):**

  f(x) = w₂·z₂(x) + w₁·min(z₁(x), z₂(x) + κ), with (w₁, w₂) ∈ Δ and κ ∈ {0, 1, 2, 4}

* CLIP-F2's contribution can never exceed DINOv2's own logit by more than κ.
* Selected by the NP objective; tie-break prefers the smaller κ. κ = ∞ is RF.

**Simplex normalisation:** every F2 threshold rule is scale-free, so any non-negative weight vector is equivalent to its normalised version. F1-M5S vs F1-M5 therefore isolates the normalisation plus the grid restriction.

### 12.3 Attribution (paired, same rows; per seed with CIs)
| Contrast | Effect isolated |
|---|---|
| F1-M5 (F1-OP1) → F1-M5 (POOL10) | change of α / finite-sample rule |
| F1-M5 (POOL10) → RT = F1-M5 (ROB10) | **threshold rule** |
| F1-M5 → F1-M5S (both ROB10) | **weight normalisation and grid** |
| F1-M5S → RF (both ROB10) | **objective** (log-loss → NP) |
| RF → RA (both ROB10, NP) | **adaptivity** (main) |
| RA → RA-cell; RF → RF-cell | cell-wise thresholds |
| RA → OR | estimation cost (diagnostic) |

### 12.4 Condition estimator (approved, including E4)
* **Cells:** clean, smoothing (blur, downscale, upscale), jpeg, noise; multi-class logistic regression (C = 1, standardised).
* **True cell of combined conditions** (oracle and accuracy): smoothing > noise > jpeg.
* **Variants:**

  | ID | Variant |
  |---|---|
  | E1 | 17 measurements; trained on A + F |
  | E2 | trained on A only |
  | E3 | fold-internal screening: drop measurements with max(AUC, 1 − AUC) > 0.60 for clean A vs clean F |
  | E4 | differential measurements M(x) − M(blur(x, σ 0.6)), computed in memory with **identical processing for both classes**; stored images are never overwritten |

* **Selection inside each outer-training set:** cross-fitted posteriors; leakage AUC = grouped out-of-fold logistic on the posteriors, clean A vs clean F. Eligible if leakage ≤ **0.65**; choose the highest class-balanced macro cell accuracy.
* **If no variant is eligible in some outer fold of some seed**, all adaptive arms (RA, RA-cell, DRO-A, OR) are **not evaluable**.
* **Evaluation leakage** (P6) is measured on the outer out-of-fold posteriors and must be ≤ **0.70** (CI upper ≤ 0.75). **Not relaxed.**

### 12.5 Evaluation
* Blur, downscale and upscale (and every other condition) are **reported separately**, even though they are merged for estimation.
* All 18 conditions are reported.

### 12.6 Frozen criteria (S nested out-of-fold; every seed 0, 1, 2 unless stated)
Notation:
* wFPR = max_c authentic FPR; Δmax = max_c (FPR_c − FPR_clean); wAUC = min_c AUC_c; minTPR = min_c TPR_c; all over the named condition set.
* CI = photo bootstrap 95%, B 2000, seed 0, paired across arms.

| ID | Rule |
|---|---|
| **P1(m)** | K_train at ROB10 (CELL10 for cell arms): wFPR ≤ 0.10, Δmax ≤ 0.10, wAUC ≥ 0.75, minTPR ≥ 0.50 |
| **P2(m)** | K_unk, same threshold: wFPR ≤ 0.15, wAUC ≥ 0.75, minTPR ≥ 0.50 |
| **P3 (main)** | TPR(RA) − TPR(RF) ≥ 0.03 (both ROB10) on every seed **and** H1 Holm-rejected; non-inferiority on every seed with **paired** CIs: CI upper of wFPR(RA) − wFPR(RF) ≤ 0.02 and CI lower of AUC(RA) − AUC(RF) ≥ −0.010 |
| **P4(m)** | wFPR(m, ROB10) ≤ wFPR(F1-M5, F1-OP1) − 0.05 with CI upper of the difference < 0 |
| **P5(m)** | TPR(m, ROB10) − TPR(R2 DINOv2, ROB10) ≥ 0.05 (same threshold rule and α; both wFPR reported) |
| **P6** | evaluation leakage ≤ 0.70 with CI upper ≤ 0.75; macro cell accuracy ≥ 0.70 for authentic and for AI; class gap ≤ 0.10; RA swap loss (pooled TPR at ROB10) ≤ 0.02 |
| P7 (qualifying; RA-c and RF-c, per-cell Platt) | pooled ECE ≤ 0.05; per-condition ECE ≤ 0.10; Brier(RA-c) ≤ Brier(RF-c) + 0.005 |
| P8 (qualifying; RA and RF) | risk-controlling abstention: decision coverage ≥ 0.70, selective accuracy ≥ 0.95, inconclusive ≤ 0.30, per-class rejection ≤ 0.40; Mondrian conformal (α 0.10, class × cell): empirical coverage ≥ 0.87 per class |

**Risk-controlling abstention:** per estimated cell, abstain when |p − 0.5| < δ_g. δ_g is the smallest value on {0, 0.01, …, 0.49} whose inner out-of-fold decided rows give a Clopper–Pearson 95% upper bound on the error ≤ 0.05. A cell without such δ abstains entirely.

**Hypotheses** (one-sided paired photo bootstrap; p = max over seeds; Holm over 4, α 0.05):

| ID | Hypothesis |
|---|---|
| H1 | TPR(RA) > TPR(RF) |
| H2 | wFPR(RF, ROB10) < wFPR(F1-M5, F1-OP1) |
| H3 | TPR(RF) > TPR(R2) (both ROB10) |
| H4 | evaluation leakage < 0.70 |

H1 = not tested (p = 1) if adaptive is not evaluable.

### 12.7 Verdict rules (exact; applied in order)
* **Robust fixed methods:** 𝓕 = {RF, DRO-F, AN} (base {D1, D2}).
* **Fused methods:** 𝓜 = 𝓕 ∪ {RT, RA, DRO-A, RF-cell, RA-cell, RT-cell}.

0. **ADAPTIVE NOT EVALUABLE WITHOUT LEAKAGE** (prefix): no eligible estimator in some outer fold, or P6's leakage clause fails.
   * Rule 1 is skipped, and the label is combined with the first of rules 2–5 that holds.
1. **ROBUST ADAPTIVE SUPPORTED:** P6, P1(RA), P2(RA) and P3 all pass.
2. **THRESHOLD-ONLY SUFFICIENT:** P1(RT) and P2(RT) pass. This is the most parsimonious: the objective change is not needed.
3. **ROBUST FIXED SUFFICIENT:** for some m ∈ 𝓕, P1(m), P2(m) and (P4(m) or P5(m)) pass; m is named.
4. **PARTIAL:** P1(m) passes for some m ∈ 𝓜, or P3 passes, but rules 1–3 fail.
5. **NOT FEASIBLE:** no m ∈ 𝓜 meets P1. This refers **only to the tested methods, detectors, grids and data**, not a proof that no solution exists. The Pareto frontier and the best (wFPR, minTPR, wAUC) triple are reported.

**Qualifiers:** P7 or P8 failing → no claim of reliable calibration or uncertainty. Every verdict is labelled **exploratory (development data)**.

### 12.8 Arms
* **Primary α 0.10:**
  * single detectors R1, R2, R3 at ROB10, POOL10 and ROB05;
  * F1 references F1-M4, F1-M5, F1-M6 at F1-OP1, POOL10, ROB10 and ROB05;
  * F1-M5S at ROB10;
  * RT = F1-M5 at ROB10, and RT-cell;
  * RF and RA at ROB10, ROB05 and CELL10;
  * DRO-F and DRO-A at ROB10;
  * AN at ROB10;
  * OR and OR-cell (diagnostic).
* **Branch ablations:** RF and RA on {D1, D2, D3}, {D2, D3}, {D1, D3}.
* **Pareto:** RF, RA and AN re-solved, and RT and R2 re-thresholded, at α ∈ {0.05, 0.075, 0.10, 0.125, 0.15}.
* **Second looks** (frozen final models): C, X, TGIF E.
