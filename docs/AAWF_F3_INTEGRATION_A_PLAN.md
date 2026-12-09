# AAWF-F3 Integration Option A: test plan (2026-12-01)

**Status: PLAN ONLY.** Nothing has been implemented or run. No model has been fitted, and no F3, T1, T2 or P2 work has started.

**What Option A is.** It runs the **real** F3 code paths on **synthetic** data in the approved environment, so that the parts the fit-free tests cannot reach are exercised before execution. That means the real scikit-learn level-0 models, the real frozen level-1 code, final models and the propensity factory. The gap is listed in `reports/AAWF_F3_P1_CLARIFICATIONS.md` §5.1.

**What it is not:** it is not the F3 experiment. It uses no project images, features or measurements and produces no scientific result.

**What Option A involves:** real model fitting, on synthetic data only, which the code blocks without an approval record. I therefore propose two approval steps:

| Step | What happens | Needs |
|---|---|---|
| **1. Implementation** (no fitting) | write the integration module, its fit-free tests, the checker rule, a package rebuild (previous package preserved), then report | approval of this plan |
| **2. Execution** (synthetic fitting only) | one run of the integration check, then report | a separate go-ahead; I then create `approvals/f3_integration_check.json` naming the exact spec and package hashes |

## 1. Real F3 code paths tested

**How the jobs are run.**
* Every job calls the real F3 job function (`f3run.execute_job` → `pipeline.run_seed_f3` / `fit_final_arm`).
* The real factory is used: `aawf_r3d9.make_model` (StandardScaler + LogisticRegression) behind `core.FitGuard`, under a **separate operation** `f3_integration_check`.
* `fold_filter` restricts each job to outer fold 0 (LOGO: its single split) to keep cost low. The code path per fold is identical to a full run.
* One crop seed, seed 0, is used. The seed only selects the feature file, which here is synthetic.

| Job (seed 0) | Real paths exercised | Level-0 fits |
|---|---|---|
| B, fold 0 | level-0 selection and heads (F1 rule), **F1 reference level 1** (`FU.fit_level1`, `f1_ref_arms`), **F2 `fit_level1`** (condition estimator `ES.select`, per-detector Platt, solvers, thresholds, `platt_cells`, `risk_band`, `conformal_q`), `predict`, G10 Platt, `extra` records, `capture` | 495 |
| B-LOFO-blur/-resize/-jpeg/-noise, fold 0 | level-0 reuse (`level0_from`), **F2 level 1 with one family missing** (jpeg and noise also remove a whole condition-estimator cell) | 0 |
| D, fold 0 | degraded training rows (about 1,900 × 768), D-AVG Platt (`calibrators`) | 495 |
| D_half, fold 0 | sample-weighted fits (`logisticregression__sample_weight`) | 495 |
| B_pool, D_pool, fold 0 | pooled-K_train selection objective | 495 + 495 |
| D-LOFO-blur/-resize/-jpeg/-noise, fold 0 | level 0 trained and selected without h (`exclude_conds`), F2 level 1 without h, `f1_refs=False` | 4 × 495 |
| D-LOGO-sdxl, B-LOGO-sdxl | generator split with the **smallest training set** (73 photos); salts `aawf_f3\|logo\|…`; `forbid_photos` | 2 × 495 |
| Final models, arm D | heads on all 119 photos (`sel\|final`), **F2 `fit_final`**, final D-AVG and G10 Platt; **pickle and JSON dump of real objects** | 99 |
| SD3 propensity | `shortcut.propensity_factory_real` (StandardScaler + LR, C = 1), out of fold over the 5 photo folds | 5 (separate model type) |

**Totals:**
* 5,544 level-0 fits plus 5 propensity fits.
* Level-1 calls: 15 F2 `fit_level1`, 4 F1 `fit_level1`, 9 D-AVG, 15 G10 Platt.
* All of these are counted and checked against these expected numbers.

**Not called:** `evaluate`, `verdict`, `status_record`, `export`, `replay`, `freeze`. They are already fully tested fit-free, and leaving them out means no G1–G10 or outcome logic runs (§7).

## 2. Synthetic data

* **Source.** A generator function in the new module, seeded `numpy.random.default_rng(20261201)`. The data are created **in memory**, and no image is generated.
* **Photos.** 119 synthetic ids `synth:000` … `synth:118`.
  * Generator labels: 39 × `pixart_sigma_512`, 34 × `sd35_medium`, 46 × `sdxl_base_1_0`. These counts mirror the real per-generator S counts and are used as labels only.
  * The same fold rule (sha256 of id and salt) applies to the synthetic ids.
* **Features.** Same layout as the stored F1 features (shapes only, documented in the dry-run report):
  * 18 conditions (10 K_train + 8 K_unk, real condition names);
  * views Vg/Vn; CLIP 512-d, DINOv2 768-d;
  * types A/F for every condition, and A1/V for K_train.
* **Values.**
  * Gaussian, with a modest class mean shift so that AI and authentic are separable but **not** perfectly, which avoids degenerate fits.
  * Each condition gets a condition-specific perturbation so degraded rows differ from clean ones.
  * A1/V follow the same scheme.
* **Measurements.**
  * MEAS has 17 columns per condition and type; MEASOP has 17 columns.
  * Both carry a condition-cell signal that is **independent of the class**. The condition estimator then has something to learn while its leakage gate (≤ 0.65) can be passed, so the adaptive path is exercised.
  * The selected estimator variant and `adaptive_ok` are recorded for every level-1 call. If the gate is not passed, that path is recorded instead.
* **Reproducibility.** A sha256 is recorded for every generated array. The data are **not saved**: they are about 175 MB and fully reproducible from the seed.

## 3. Verifying the real level-1 training and evaluation paths without project data

For every job, the run records and asserts the following:

1. **Completion.** The job completes without exception. Captured warnings (e.g. `ConvergenceWarning`) are recorded verbatim, not suppressed.
2. **Fit counts.** Exact level-0 counts (`CountingFactory`) and exact level-1 call counts (counters around the real functions).
3. **Structural checks on the produced fold**, using the same rules as T3:
   * every (photo, condition, class) of the fold's test photos is scored exactly once;
   * level-1 rows come only from training photos;
   * level-1 conditions are exactly the expected threshold set (LOFO: no h; LOGO: no held-out-generator photo);
   * every recorded ROB05/ROB10 equals the frozen rule recomputed from the recorded OOF scores;
   * stored decisions equal score ≥ τ;
   * all scores are finite;
   * the record schema is complete (`extra` fields, salts, recipes).
4. **Missing family or cell (decision D8 path).** For B/D-LOFO-jpeg and -noise, record that `ES.select` and `fit_level1` completed, which variant was chosen, and which cells exist.
   * If any of these raises, it is recorded as **INTEGRATION FAIL** for that path. It is not fixed or skipped.
5. **Real objects.**
   * The final-model pickle is loaded back in the same process and re-scores the synthetic inputs **identically**.
   * The `model_json` dumps of the real Pipeline, CellEstimator and level-1 parameters are complete and JSON-serialisable.
   * The `recs` records round-trip through JSON.
6. **Determinism.** Job B, fold 0 is run **twice** in separate fresh processes. Its outputs (scores, thresholds, recipes, recorded hashes) must be byte-identical.
7. **Environment.**
   * `k-sky_t1` (OpenBLAS SkylakeX, 1 thread), verified before and after each child process with threadpoolctl.
   * Lock versions numpy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1 in `envs/f3_t2_py313`, as for T2.
8. **Timing (P5 evidence).** Wall time per job, per level-0 fit type (clean rows vs degraded rows), and per level-1 call.
   * These are measured on synthetic data, so solver iteration counts may differ from real data. This is stated in the report.

**Pass rule (technical only):** INTEGRATION PASS requires items 1–7 to hold for every job, plus §4 and §5.
* Any failure → **INTEGRATION FAIL**. I would stop and report, with no repair without your approval.

## 4. Preventing access to reserved test, C/X and project data

1. **No project inputs in code.**
   * The integration module does not import `aawf_f3.inputs` and does not call `s_photos`, `load_s_inputs` or `verify_inputs`.
   * No path under `data/incoming/`, `data/colab_runs/`, the run-3 manifest archive, or any test-split file appears in it.
   * A fit-free test asserts this by inspecting its source and imports.
2. **Runtime file-access audit.** Every child process installs a Python audit hook (`sys.addaudithook`, event `open`) **before** importing numerical code.
   * **Allowed:** the Python installation and site-packages of `envs/f3_t2_py313`; the hash-verified frozen code cache (`experiments/aawf_f3/_frozen_cache/`); the F3 package source; the integration output directory.
   * **Anything else** aborts the process with status INVALID before any further work. This includes any path containing `data/incoming`, `aawf_fusion_p1(1)`, `frozen_test_split`, `features/C|X|E`, `C_*`, `X_*` or `E_*` results.
   * The full list of opened paths is saved as evidence (`audit_opens.json`).
3. **Existing guards stay active:**
   * `core.guard_path` (C/X/E and the duplicate folder refused);
   * `core.check_condition` (reserved conditions refused);
   * `FitGuard` (real fits only under the named operation).
4. **Separation from the experiment.**
   * The approval record names operation `f3_integration_check`, so it cannot authorise `f3_experiment`.
   * `f3run.run` still requires `f3_experiment.json`, and T0(b) is PENDING, so F3 itself remains impossible to start.

## 5. Verifying that nothing historical changes

* **Snapshots before and after:** sha256 of every protected artefact, compared file by file:
  * all packages (current, v1–v5);
  * approval records;
  * T1/T2 outputs, the dry run, the fit-count CSV;
  * all F3 reports and docs;
  * the F1/F2 incoming folders (hash comparison only, the existing checker method; never opened by the run);
  * the frozen code cache.
* **Integrity checker before and after.**
  * Updated in Step 1 with a rule that permits `data/f3_runs/integration_check/` **only** with a valid `f3_integration_check.json`, plus a spec-hash cross-check.
  * Expected: all checks PASS, with `experiment/` still absent and no `f3_experiment.json`.
* **Package.**
  * Step 1 rebuilds it, adding the integration module, and preserves the current `396b1125…` as `_v6_396b11`.
  * Step 2 does **not** rebuild. The run refuses to start unless the working tree equals the approved package.
* **Expected differences after Step 2:** only the new directory `data/f3_runs/integration_check/`, the new approval record and the new report.

## 6. Outputs and evidence

**In `data/f3_runs/integration_check/`** (JSON and Markdown only; no model or image files):

| File | Content |
|---|---|
| `integration_spec.json` / `.sha256` | jobs, expected counts, synthetic-data parameters and seed, allow-list, pass rule |
| `synthetic_data_manifest.json` | shape and sha256 of every generated array (the data themselves are not stored) |
| `job_<name>.json` | per job:<ul><li>status;</li><li>level-0 and level-1 counts against expected;</li><li>ES.select variant / `adaptive_ok`;</li><li>structural-check results;</li><li>warnings;</li><li>timings;</li><li>threadpools before/after;</li><li>versions;</li><li>output hashes</li></ul> |
| `real_objects_check.json` | pickle round-trip (identical re-scores), JSON-dump completeness |
| `determinism_check.json` | B fold-0 run twice: byte-identical or not |
| `audit_opens.json` | every file opened by every child process; disallowed count (must be 0) |
| `run_log.json` | orchestrator log; return codes |
| `INTEGRATION_REPORT.md` | summary with the banner (§7) |

**Elsewhere:**
* **`reports/AAWF_F3_INTEGRATION_A_RESULT.md`:**
  * the PASS/FAIL table;
  * timings, clearly marked "synthetic data";
  * the before/after integrity and hash comparison;
  * confirmations.
* **Step 1 report:**
  * changed files;
  * fit-free tests, which may run the integration orchestrator with the stub model and fake level 1 to check plumbing;
  * the new package and spec hashes.

## 7. Why this does not count as the F3 experiment

1. **Data:** synthetic random arrays with `synth:` ids. No project image, feature or measurement is read, which the audit log demonstrates.
2. **No scientific computation:** `evaluate`, `verdict`, `status_record`, `export`, `replay` and `freeze` are **not called**. No G1–G10, hypothesis test, outcome category or verdict is produced, and no AUC, TPR or FPR is reported as a result. Recorded scores serve only the structural checks.
3. **Separate identity:**
   * operation `f3_integration_check`, its own spec hash and its own output directory;
   * `f3_experiment.json` is never created, and `data/f3_runs/experiment/` stays absent (checker);
   * the 5,549 fits are not part of the 77,220 F3 fits.
4. **Labelling:** every output and report carries the banner "SOFTWARE INTEGRATION CHECK — SYNTHETIC DATA — NOT F3 EVIDENCE — NO SCIENTIFIC RESULT".
5. **No reuse:**
   * nothing from this run (models, scores, thresholds, timings) feeds into the F3 experiment;
   * F3 refits everything from scratch on real data under its own approval;
   * the timings inform only the P5 runtime plan.

## 8. Cost and risks

* **Runtime (estimate):** about 30–90 min, mostly in level 1 (about 19 level-1 calls at roughly 45–90 s each) and the D-type level-0 fits.
* **Storage:** under 5 MB of JSON.
* **Risk: a level-1 path fails on synthetic data** (for example, no estimator variant passes the leakage gate). The failure is reported as observed.
  * Where it reflects the synthetic design rather than the code, I would propose a revised synthetic generator for your approval. I would not change F3 code.
* **Risk: convergence warnings.** These are recorded and reported. They are expected to differ from the real data.

## 9. Approval requested

1. **Approve this plan for Step 1:** implementation, fit-free tests, checker rule, package rebuild (no fitting).
2. **Step 2 later:** after the Step 1 report, a separate go-ahead to create `approvals/f3_integration_check.json` (exact spec and package hashes) and run the check once.

I'm stopping here.
