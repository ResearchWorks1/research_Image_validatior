# AAWF-F3 implementation preparation: delivery report (2026-11-30)

**Approved scope (user, 2026-11-30):** implement and package the F3 pipeline; prepare the laptop dry run; add the T2 checks V1–V4, the environment pin and reproducibility checks, the fold-and-fit isolation checks and automated tests; run only tests and dry-run checks that **do not fit or train detector models**.

* **Result:** done. **No model was fitted.** Every fitting entry point is blocked in code until a written approval record exists, and none exists.
* **Design followed:** `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md` v5. Comparator `RF@0.05|ROB05`; G1–G3, the v5 simulation, the secondary criteria, held-out protocols, verdict tags and failure wording are preserved.
* **Unchanged:** all frozen Phase 2 results and verdicts; the 0.65 gate; the 0.8345 FAIL.

---

## 1. Implementation

**Package:** `experiments/aawf_f3/` → `dist/aawf_f3_package.zip`
* sha256 `69963221679b8cfc33d8c2f43e8aa715328e013813c08bd43913ef77c5a3b8c6`.
* Deterministic build (two consecutive builds gave identical hashes before the final edit; it was rebuilt once after the edit).
* **Config sha256:** `9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296`.

| Module | Content |
|---|---|
| `core.py` | design-v5 constants (K_train/K_unk/reserved, families, arms, comparator, criteria G1–G10 verbatim); **frozen-code loader** (extracts and imports F1/F2/R3-D9/R3-D8 code only from the hash-verified F2 package `027a427e…`, never from working-tree copies); **protected-data guard** (`guard_path`: refuses the duplicate folder always, and C/X/E feature and result paths before a verified F3 freeze); `check_condition` (refuses reserved and unknown conditions); **`FitGuard` / `require_fit_approval`** (a real model factory raises `FittingNotApproved` unless `approvals/<operation>.json` exists); environment report against the pin |
| `inputs.py` | S-scope input verification (F1/F2 review records; C/X/E files excluded); S photo partition from the run-3 manifests (frozen R3-D9 code; non-S rows discarded; split guard); S feature loading via the frozen F2 loader |
| `level0.py` | the F1 level-0 procedure (`select_recipe`, `fit_detector`, `level0_cross`) mirrored line by line. The **only** change is the arm's training rows for D1/D2 (D3 always clean-trained). The F1 selection objective is used for both primary arms; the pooled-K_train objective only for the sensitivity arms; sample weights only for D-half |
| `pipeline.py` | `run_seed_f3`: a copy of F2 `run_seed` with the F3 level-0 wrapper. Level-1 is the frozen F2/F1 code unchanged. It records per fold the **numerical ROB05/ROB10 thresholds**, weights and level-1 cross-fitted OOF vectors of RF@0.05 and RF (for V1/V2 and the bootstrap), plus the D-AVG arm. Runtime assertions: outer train/test disjoint; level-1 rows ⊂ outer-training; prediction rows ⊂ outer-test. `run_arm` requires an approved `FitGuard` |
| `t2.py` | T1 (level-0 OOF vs stored `zout`) and T2: weights exact; **V1** ROB10 numerical anchor; **V2** independent re-implementation of the threshold rule recomputing τ₀₅/τ₁₀ from the recorded OOF vector; **V3** τ₀₅ inside the stored decision-implied interval; **V4** per-row decisions and all confusion counts. Exact vs decision-level fallback ("numerical exactness not established") vs FAIL |
| `metrics.py` | design-v5 definitions (FPR/TPR per condition, wFPR, min-TPR, increase = stored F2 `dmax`, AUC, worst AUC); **photo bootstrap with ROB05 thresholds re-estimated per replicate** from the resampled training-photo OOF scores; one-sided p; Holm; equal-count ECE |
| `verdict.py` | G1/G2/G3 evaluation with the exact v5 thresholds; verdict rule; qualifiers; fixed failure wording (G4/G8/G9) and the shortcut wording rule |
| `rows.py` | index-level **fit plan and leakage audit** for every arm, LOFO family and LOGO generator, without features or fitting |
| `runner.py` | `dryrun` (no fitting); `t2` and `experiment` stages **gated** by approval records (they raise `FittingNotApproved`); C/X stage not implemented (post-freeze only) |
| `tests_f3.py` | automated tests (§2) |
| `build_f3.py`, `requirements_pinned.txt`, `approvals/README.md` | package build (embeds the frozen F2 zip byte-for-byte); pinned versions of the F2 run; approval record format (**no record present**) |

Guide: `docs/AAWF_F3_GUIDE.md`.

## 2. Tests

Command: `python -m aawf_f3.tests_f3`. **Result: 9/9 PASS; 1 group skipped by design.**

| Test | What it verifies | Fitting? |
|---|---|---|
| `t_frozen_code_loaded` | all F1/F2 modules are imported from the hash-verified F2 package | no |
| `t_config_and_criteria` | G1–G3 thresholds, comparator, operating point, disjoint K_train/K_unk, stable config hash | no |
| `t_guards` | real factory blocked; stub allowed; duplicate and C/X paths refused; reserved conditions refused | no |
| `t_level0_clean_equals_F1` | **T1 logic:** with clean rows, the F3 wrapper reproduces the frozen F1 `level0_cross` and `fit_detector` exactly (recipes and all score arrays) on synthetic data | no: a **fit-free stub** whose output is a hash of its training rows (it learns nothing) |
| `t_level0_D_rows` | D-arm rows = photos × 10 K_train × 2 types, class-balanced; the clean block equals F1 rows; D-half weights 0.5/0.5; K_unk and reserved refused; D3 stays clean-trained | no (stub) |
| `t_fit_plan_isolation` | no isolation check fails for any arm; LOFO removes the family from D1/D2 training; LOGO split excludes the generator | no |
| `t_tau_rules` | the independent threshold rule (V2) and the weighted rule (bootstrap) equal the frozen F2 `tau_rob` on 50 random cases with ties; decisions bound τ to an interval | no |
| `t_check_T2_logic` | T2 classification: exact → PASS; 1e-12 score perturbation → decision-level fallback; a flipped decision → FAIL | no |
| `t_metrics_and_verdict` | increase = max(FPR_c − FPR_clean); wFPR/min-TPR definitions; bootstrap shape; Holm; verdict paths (SUPPORTED, PARTIAL via the increase clause, NOT SUPPORTED via the every-seed clause, NOT EVALUABLE); qualifiers | no |
| **Skipped by design** | level-1 integration (F2 `fit_level1`, D-AVG Platt) and end-to-end `run_seed_f3` | would fit Platt and condition-estimator logistic models, even on synthetic data, so not run without approval |

**Sensitivity check of the T1 test** (ad hoc, stub): the D arm differs from F1 in 112 score arrays, while D3 is identical across arms. The equivalence test can therefore detect row changes.

## 3. Dry-run verification

Command: `python -m aawf_f3.runner dryrun`. Output: `data/f3_dryrun/dryrun_report.json`, `fit_plan.json`. **Result: ok = true** (3.2 s, laptop).

| Check | Result |
|---|---|
| S-scope inputs | F1: 93 S-scope files match the review record (151 C/X/E files excluded, not opened). F2: 41 match (40 excluded). F2 package sha `027a427e…` verified |
| Photos | 119 S photos (PixArt 39, SD3.5 34, SDXL 46), split "training" only |
| Fold map | F1 outer folds recomputed from photo ids are **identical to the stored F2 per-row folds** in seeds 0, 1, 2 |
| S features | 224 arrays per seed, all finite; the 10 K_train and 8 K_unk conditions present; types A/F/A1/V in K_train; measurements and E4 measurements present |
| Fit plan + leakage audit | **10,410 isolation checks, 0 failed**, over arms B, D, D_half, B_pool, D_pool, LOFO × 4 and LOGO × 3. The LOGO held-out generator is excluded from training for all three generators |
| T2 targets | extracted for all seeds (per-fold weights and `thr_ROB10`; decisions; counts of `RF@0.05|ROB05`, `RF|ROB05`, `RF|ROB10`) |
| Decision intervals | RF@0.05 ROB05 interval widths 0.0011–0.137 (median 0.012); every stored ROB10 lies inside its own interval (60 seed × fold × method × rule cases) |
| Guards | real fitting blocked (`FittingNotApproved`); duplicate, C features, X features and C results refused; reserved condition refused |
| Gated stage | `runner t2` raises `FittingNotApproved` (no approval record) |
| Environment | **laptop does not match the pin**: Python 3.11.9, scikit-learn 1.9.1, scipy 1.17.1 (numpy 2.4.6 matches). Bit-exact T2 requires the pinned environment |

**Fit plan** (level-0 logistic-regression fits per seed, including recipe selection and the clean-trained aligned-CLIP head required for F2 parity):

| Arm | Fits per seed |
|---|---|
| B | 2,475 |
| D | 2,475 |
| D-half | 2,475 |
| B-pool | 2,475 |
| D-pool | 2,475 |
| each LOFO family | 2,475 |
| each LOGO generator | 495 |
| **Total** | **23,760 per seed; 71,280 over 3 seeds**, plus level-1 fits per outer fold |

**Correction to the earlier design estimate.** This count is larger than the v3/v5 estimate (about 27,000 fits, 2–5 h).
* That estimate omitted the D3 head and under-counted the sensitivity arms.
* D-type fits also use about 10× more training rows.
* The realistic CPU time for the full experiment is therefore uncertain, roughly 5–25 h. It should be measured during the approved T2 run (B arm ≈ F2 S stage) before the experiment is approved.

## 4. Approval request: the first fitting operation (stop point)

| Item | Details |
|---|---|
| Operation | **T1/T2 reproduction** (`t2_reproduction`) |
| Required for | the T2 reproduction gate of the comparator. **It is not part of the F3 experiment.** It also yields the fold models S1 could later reuse |
| Models that would be fitted | B-arm level-0 heads: StandardScaler + class-balanced logistic regression for D1 (CLIP-F2), D2 (DINOv2-F2) and D3 (aligned CLIP), **clean rows only**, with F1 recipe selection (2,475 fits per seed). Per outer fold, the frozen F1 and F2 level-1 (per-detector Platt; condition-estimator logistic models; `np_fix`, RA, DRO and AN solvers; risk and conformal quantiles), exactly as F2. Seeds 0–2 × 5 outer folds |
| Development features loaded | `data/incoming/aawf_fusion_p1/features/S/<18 conditions>__s{0,1,2}.npz` and `__meas.npz`; `data/incoming/aawf_fusion_p2/features_op/S/*__measop.npz`. **S only** |
| Training rows | per outer fold, the outer-training S photos only (94–96). Level-0: clean A/F (D3: clean A1/V). Level-1: inner out-of-fold level-0 scores of those photos over the 10 K_train conditions. No outer-test photo, no C/X/E, no reserved photo |
| Outputs that would be created | new `data/f3_runs/t2/`: per-seed predictions, records with numerical ROB05/ROB10 thresholds and level-1 OOF vectors, fold-model pickles with JSON coefficients, and the T1/T2 report (V1–V4). Historical F1/F2 files are only read |
| Environment | the pinned F2 environment (not the laptop) |
| Estimated runtime | about 1.5–3 h CPU |
| Approval needed | your separate go-ahead, recorded as `experiments/aawf_f3/approvals/t2_reproduction.json`. **Also needed:** the choice of environment. Colab is not approved; the laptop does not match the pin |

The F3 experiment proper (`f3_experiment`) is listed in the dry-run report. It needs a later, separate approval, after T2 passes.

## 5. Files changed
| File | Change |
|---|---|
| `experiments/review_p2/verify_no_execution.py` | check updated for the approved F3 package: it now forbids `data/f3_runs/` and any approval record, and the media check ignores the frozen-code extraction cache. 29/29 PASS |
| `docs/AAWF_RESEARCH_ROADMAP.md`, `reports/PHASE2_RUN3_PROGRESS.md` | status entries (§8) |

No design document was edited. v1–v5 are preserved.

## 6. Files created
* **F3 package:** `experiments/aawf_f3/aawf_f3/` (`__init__`, `core`, `inputs`, `level0`, `pipeline`, `t2`, `metrics`, `verdict`, `rows`, `runner`, `tests_f3`), `experiments/aawf_f3/build_f3.py`, `requirements_pinned.txt`, `approvals/README.md`.
* **Build output:** `dist/aawf_f3_package.zip`, `dist/aawf_f3_package.sha256`.
* **Frozen-code cache:** `experiments/aawf_f3/_frozen_cache/027a427e3e01/`, an extraction of the hash-verified F2 package. Not part of the package; can be deleted at any time.
* **Dry-run outputs:** `data/f3_dryrun/dryrun_report.json`, `data/f3_dryrun/fit_plan.json`.
* **Docs:** `docs/AAWF_F3_GUIDE.md`, this report.

## 7. Data accessed

| Data | Access | Purpose |
|---|---|---|
| S features (`aawf_fusion_p1/features/S/*`), S measurements, S E4 measurements (`aawf_fusion_p2/features_op/S/*`) | loaded (dry run) | hashes, shapes, finiteness |
| F1 `S/zout_s*`, `S/folds_s*`; F2 `S/flat_s*`, `S/recs_s*`, `S_results.json` (S part) | read | T2 targets, fold-map check, decision intervals |
| run-3 `work_state_gpu.tar` | **two manifest files only** | S photo partition (non-S rows discarded) |
| Frozen F2 package zip | read + extracted | code import |
| **Repository integrity check** (`verify_no_execution.py`) | **read the bytes of every file** in the six reviewed incoming folders, **including stored validation/FLUX feature and score files**, to compute sha256 | evidence-preservation check (as in earlier deliveries). **No content parsed or used.** The F3 dry run itself excluded these files. I can restrict this check to S scope if you prefer |
| Validation, FLUX, Tier B, the 28 reserved test photos (images) | **not opened** | — |
| Duplicate folder | hashed by the integrity check only (bytes), never read by F3 (refused) | — |

## 8. Operations deliberately not performed
* **No model fitting or training** of any kind on project data:
  * no T1/T2 reproduction;
  * no level-1 or Platt fits, even on synthetic data (the integration tests were skipped);
  * no fold-model reconstruction.
* No F3 experiment; no Colab run; no freeze; no C/X evaluation.
* No image generation; no S1 primary arm, exploratory configurations or pre-pilot (S1 postponed until after F3).
* No change to frozen Phase 2 results or verdicts, the 0.65 gate or the 0.8345 FAIL.
* No CP2, Phase 3 or blockchain work.
* The duplicate folder was not deleted.
* Nothing committed or pushed.

## 9. Known limitations of this preparation
1. **Integration not exercised:** the level-1 integration (F2 `fit_level1` inside `run_seed_f3`, D-AVG) is untested because testing it requires fitting. T2 will exercise it.
2. **Laptop environment** does not match the pin, so bit-exact T2 requires a pinned environment.
3. **Packaged layout:** paths under `data/` assume the repository layout. Configurable paths for another machine are not yet implemented.
4. **Runtime:** the experiment estimate was revised upward (§3).
5. **C/X stage:** not implemented, by design (post-freeze).

---
**Correction note (2026-11-30, environment reconciliation).** The Environment row above lists the versions of the **laptop project `.venv`** (Python 3.11.9, scikit-learn 1.9.1, scipy 1.17.1), which ran the dry run. It does **not** describe the F2 run. The F2 run environment, and the T2 pin, is Python 3.13.18, numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1 (`f2_report.json`). Details: `reports/AAWF_F3_ENVIRONMENT_RECONCILIATION.md`. Original text preserved in `AAWF_F3_IMPLEMENTATION_DELIVERY_v1.md`.
