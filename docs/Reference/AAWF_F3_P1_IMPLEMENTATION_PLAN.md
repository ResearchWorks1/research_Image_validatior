# AAWF-F3 P1: implementation plan for the experiment stage (2026-11-30)

**Status: PLAN ONLY. No code has been edited.** Implementation starts only after your written approval of this plan (and of the decisions in §5).

**Scope:** prerequisite P1 of `reports/AAWF_F3_READINESS_REVIEW.md` §6. P2–P7 are out of scope.

**What P1 delivers:** fit-free tested code. It does not deliver an experimental result.

**Not done in P1:**
* no model fitting, no F3 execution, no T1/T2 re-run;
* no F3 approval record;
* no change to T1/T2 outputs, verdicts, datasets, historical approval records, thresholds, criteria or design v5 / A1.

## 0. Fixed reference points (read-only)

| Item | Value |
|---|---|
| Design v5 | `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`, sha `d37a044b…33ba` (unchanged) |
| Amendment A1 rev. 2 | `docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md`, sha `c007c99d…ea74` (unchanged) |
| T2 result (comparator label source) | `data/f3_runs/t2/T2_RESULT.json`, sha `cbd5ca55…6573`. `overall.final` = "PASS (reproduced at decision level; numerical exactness not established)" |
| Criteria | `aawf_f3.core.CRITERIA` (G1–G10 numbers), **not edited**. `core.py` is not edited at all, so `config_sha256` is unchanged |
| Current package | `dist/aawf_f3_package.zip` `c24530e3…0106`. It will be preserved as `_v4_c24530` before the rebuild |
| Fit plan (dry run) | 23,760 level-0 fits per seed (71,280 total). Corrections in §5, D3–D4 |

## 1. What exists and what is missing (code inspection)

| Component (design ref.) | Exists | Missing |
|---|---|---|
| Arms B, D, D_half, B_pool, D_pool (§4.2) | `level0.py` (arm training rows, both selection objectives, clean weighting); `pipeline.run_seed_f3` (nested F2 S stage per arm; D-AVG for D arms) | a driver that runs the arms over seeds with resumable outputs; recording of level-1 OOF for single heads (G8) and of the G10 calibration |
| LOFO (§5.5, G6) | index-level plan only (`rows.plan_arm(exclude_family=…)`) | level-0 training without family h; level-1 rows, Platt, weights and τ on K_train minus h; B-LOFO (clean heads, calibration/weights/τ without h); runtime assertions; logging of the τ condition set |
| LOGO (§5.5, G7) | index-level split (`rows.logo_outer`), with plan salts `inner|0` rather than the design salt | generator outer split with salt family `aawf_f3|logo|<g>`; D-LOGO **and B-LOGO**; final heads refit on the training generators; per-g evaluation |
| G1, G2 (§6.2) | `verdict.g1/g2`; `metrics.summary`, `boot_delta_min_tpr` | wiring to the real arm records |
| G3 | `verdict.g3` (expects a bootstrap) | ΔAUC photo bootstrap (weighted Mann-Whitney) |
| G4–G10 (§6.3) | qualifier labels and wording only | all computations and pass flags; ECE wiring; SELECTION-SENSITIVE rule |
| H1–H4 + Holm | `metrics.one_sided_p`, `metrics.holm` | the four bootstrap tests on one shared, paired replicate matrix |
| SD1–SD5 (§7.1) | none | all |
| T0(b), T3, T4, T5 (§6.1) | T0(a)/(c)/(d) guards in `core`/`inputs` | completeness gate (T3); freeze writer and verifier (T4); per-image files (T5); T0(b) see D7 |
| Reproducibility artefacts (§8) | none | per-image CSV + NPZ; selection logs; JSON coefficient dumps and model hashes; `replay.py` |
| Decision-level label (A1 rev. 2 §4; P4) | none (`verdict.verdict` has no such field) | label read from the hash-verified T2 result, attached to every result file and refused if absent |
| Runner `experiment` | `runner.gated()` only raises | approval-validated, environment-checked, resumable stage |
| Integrity checker | T1/T2 support | F3 spec hash; experiment-output rules (allowed only under a valid future approval; currently must be absent) |

## 2. Files to change or add

All paths are under `experiments/aawf_f3/aawf_f3/` unless stated.

| File | Change |
|---|---|
| `level0.py` (edit) | Add an optional explicit `exclude_conds` to `fit_detector` / `level0_cross` (LOFO). It asserts that no excluded or K_unk condition enters training rows or the selection objective. **Defaults leave the B/D code path byte-for-byte unchanged in behaviour.** An existing test (`t_level0_clean_equals_F1`) plus a new golden test prove this |
| `pipeline.py` (edit, additive) | `run_seed_f3` gets optional parameters, all defaulting to current behaviour: `level1_conds` (LOFO), `outer` + `salts` (LOGO), `extra_record` (R1/R2 level-1 OOF for G8; G10 fused Platt; τ condition set), `level0_from` (B-LOFO reuses the arm-B level-0 scores; no new level-0 fit) and `level1_impl` (injection point used only by the fit-free tests). New `fit_final_arm` (see D4) |
| `metrics.py` (edit, additive) | `weighted_auc`; `boot_weights(B, n, seed=0)` (one B × 119 matrix shared by every quantity, so all tests are paired and drawn in the existing rng order); `arm_quantities(rec, w, tau_conds, eval_conds)` returning min-TPR, wFPR, inc, clean/worst AUC and per-condition rates; family and K_unk variants; LOGO quantities; `ece_pooled_and_by_condition` |
| `verdict.py` (edit) | `g4`–`g10`, `selection_sensitive`, `holm_H1_H4`, `t_gates`, and fixed-wording fill (§6.6). `verdict()` gains a **required** `comparator_label` argument. The existing call in a test is updated; no threshold changes |
| `evaluate.py` (new) | pure arrays: builds all G1–G10, H1–H4 and SD results from stored arm records, plus the per-seed / mean / CI tables of §6.0. No fitting |
| `shortcut.py` (new) | SD1 cross-condition stress AUC (clean AI vs blur0.8 / down0.5 authentic); SD2 within-class Spearman with `hf_ratio`, `log_lap_var`, `log_tenengrad`; SD3 overlap-weighted clean AUC; SD4 the restated gate (0.65 / 0.8345 FAIL); SD5 discordant vs concordant within-pair accuracy defined as in S0 (`s0_analysis.smoothness_index`, `paired_acc`). Per head (R1, R2) and fusion (RF@0.05, RF, DAVG), per arm B/D, per seed. The SD3 propensity is fitted only in the experiment process (D1) |
| `export.py` (new) | per-image CSV + NPZ for every arm, seed and outer-held-out row: photo id, generator, condition, crop seed, class, raw logit per head, calibrated head scores, fused score, calibrated probability, fold, threshold, decision. A second per-image file holds the level-1 OOF rows the thresholds come from. Also selection logs, model JSON coefficients and model hashes |
| `freeze.py` (new) | T3 completeness gate: every (photo, condition, class, seed) scored exactly once per arm; fold grouping; no held-out photo or condition in a fit. T4 write-once freeze (same semantics as the frozen `write_lock`: identical rewrite is a no-op, different content is refused), `freeze.sha256`, `require_freeze()` (re-hashes every frozen file). C/X access stays refused unless `require_freeze()` passes. The `cx` stage itself stays unimplemented |
| `replay.py` (new; numpy + stdlib only) | recomputes every reported metric from the per-image files alone (§8), with **independent code** (it does not import `metrics`/`evaluate`, like V2), including the bootstraps. It reports any difference |
| `f3run.py` (new) | experiment spec + `spec_sha256()`; `validate_approval()` checks spec sha, package sha, design v5 sha, A1 rev. 2 path + sha, T2_RESULT sha and its PASS status, and `k-sky_t1`. Also: environment verification (reuses `probe.verify_threadpools` / `child_env`, lock versions, `envs/f3_t2_py313`); a stdlib-only orchestrator running one fresh child process per (unit, seed); atomic, hash-logged unit outputs with resume (completed units re-verified by hash, never silently recomputed); evaluation, T-gates, verdict, export, freeze. The staging order and stop rule are a spec parameter, left to P5 |
| `runner.py` (edit) | stage `experiment` → `f3run.run()`, which raises `FittingNotApproved` without a valid `approvals/f3_experiment.json`. `cx` keeps refusing |
| `rows.py` (edit; index level only) | LOGO plan uses the design salt family; adds B-LOGO and (per D4) final-model fits to the plan and audit. Corrected fit totals are reported in the completion report. The stored `data/f3_dryrun/` outputs are **not** regenerated |
| `tests_f3.py` (edit) | new fit-free tests (§4). Existing 26 tests kept; only the `verdict()` call is updated for the new required argument |
| `experiments/aawf_f3/build_f3.py` | no logic change (it already globs `aawf_f3/*.py`); rebuild after preserving the current zip as `_v4_c24530` |
| `experiments/aawf_f3/approvals/README.md` | documents the required fields of a future `f3_experiment.json`. **No record is created** |
| `experiments/review_p2/verify_no_execution.py` | adds the F3 spec-hash cross-check. `data/f3_runs/experiment/` is allowed only under a valid future approval and must currently be absent. T1/T2 rules unchanged |
| Not touched | `core.py`, `t2.py`, `t2run.py`, `probe.py`, `inputs.py`; design v5; A1 (both revisions); `data/f3_runs/env_probe/`, `data/f3_runs/t2/`; all historical inputs and approval records |

## 3. How each required component will be implemented

1. **Experiment units.** One unit = (arm, seed):
   * primary/sensitivity units: B, D, D_half, B_pool, D_pool;
   * LOFO units: D-LOFO-h (4), each with its B-LOFO-h counterpart, which reuses arm B's level-0 scores and refits only level 1;
   * LOGO units: D-LOGO-g and B-LOGO-g (3 each).

   D-AVG is computed inside the D unit (existing code). Each unit writes `flat`, `recs`, `zout`, selection tables and model coefficient dumps atomically, plus a unit hash entry in `run_log.json`.
2. **LOFO.**
   * Level 0 trains on clean + (K_train minus h), with recipes re-selected (F1 clean-AUC rule).
   * Level-1 rows are built with `make_rows(…, K_train minus h)` and fed to the **unchanged** frozen `PL.fit_level1`.
   * The frozen `tau_rob`, `tau_rob_matrix` and `_tpr_stats` skip conditions with no rows (verified in the frozen source), so Platt, `np_fix` and ROB05 then exclude h.
   * Evaluation rows contain all 18 conditions.
   * Runtime assertions:
     * no h row in any level-0 training row, level-1 row or τ;
     * the τ condition set is logged per fold.
   * "h-related unseen" K_unk conditions are reported separately and are not part of G6.
3. **LOGO.**
   * One outer split: train = the two other generators, test = g.
   * Inner level-0 folds use salt `aawf_f3|logo|<g>`, then `…|sel<j>` per fold, mirroring F1's `level0_cross` convention.
   * The other salts are given in D2.
   * Final heads are refit on all training-generator photos.
   * Assertion: no photo of g in any fit, selection, calibration or threshold.
4. **Bootstrap and tests.**
   * One `default_rng(0)` photo-weight matrix (B = 2000 × 119) is shared by G1, G3, G4 CI, G5, G8, G9 and all reported CIs, so every comparison is paired.
   * ROB05 is re-estimated from the weighted level-1 OOF scores in each replicate (existing `rob_tau`).
   * H1 (D-RF05 vs B-RF05), H2 (DA-CLIP R1 vs B-CLIP R1), H3 (DA-DINO R2 vs B-DINO R2) and H4 (D-AVG vs B-RF05) use p = (1 + #{Δ*_b ≤ 0}) / (B + 1), with Holm over H1–H4 at α 0.05.
5. **G3–G10.** Exactly as in §6.2–§6.3, with the numbers from `core.CRITERIA`.
   * G3: percentile lower bound of the ΔAUC (clean) bootstrap ≥ −0.02.
   * G4: point estimates, CI reported.
   * G5: K_unk analogues with K_train τ.
   * G6: per family, all four required.
   * G7: per generator, all three required, with B-LOGO reported alongside.
   * G8: both heads Holm-rejected.
   * G9: H4 Holm-rejected.
   * G10: equal-count 10-bin ECE of the Platt-calibrated D-RF05 probability, pooled ≤ 0.05 and per-condition max ≤ 0.10, mean over seeds. The Platt is fitted in the experiment process on cross-fitted level-1 OOF fused scores and recorded (D5).
   * SELECTION-SENSITIVE: pooled-arm mean Δ < 0.05 or a sign different from the primary.
6. **Verdict and label.**
   * `verdict()` gives NOT EVALUABLE if any T-gate fails; otherwise it applies the §6.5 rule.
   * Every result, report and per-image metadata file carries the comparator label "comparator reproduced at decision level; numerical exactness not established", read from the hash-verified T2 result.
   * It refuses if the T2 file hash, or its PASS status, does not match.
   * The shortcut statement (§7.3) and the gate restatement are always attached.
7. **Freeze and completeness.**
   * T3 runs over all units before evaluation.
   * The freeze is written after evaluation and before any C/X access. It contains the config, spec, package, input and unit-file hashes, `S_results.json`, `verdict.json`, model hashes, the environment record and the label.
8. **Replay.** `replay.py --dir <experiment dir>` recomputes all metrics, CIs, p-values and pass flags from the per-image files and compares them with `S_results.json`. A mismatch gives a non-zero exit code.

## 4. Tests (fit-free; nothing reads real features or writes in `data/f3_runs/`)

As now, level 0 uses the hash stub model. **Level 1 is replaced by a deterministic fake via `level1_impl`.** The existing policy is that level-1 code, which does Platt / estimator logistic fits, is not run in tests, even on synthetic data.

| Group | Tests |
|---|---|
| T2 code path unchanged | `run_seed_f3` with default parameters yields byte-identical recs/rows to the pre-P1 code on the stub (golden hash taken before editing) |
| LOFO leakage | no h condition in any training row, level-1 row or τ set, for every h; recipes re-selected; B-LOFO makes no level-0 fit |
| LOGO leakage | no g photo in any fit, selection, calibration or τ; salts as specified; train/test = generator partition |
| Condition guards | K_unk or reserved conditions in a fit raise; excluded-family rows raise |
| Metrics | weighted τ = frozen `tau_rule` (unit weights); weighted AUC = Mann-Whitney (unit weights); identity bootstrap = point estimate; shared paired W; p-value formula; Holm on known cases; ECE known values |
| Criteria | every G1–G10 boundary exactly at and either side of its threshold (values from `CRITERIA`, never redefined); SELECTION-SENSITIVE cases; Holm interplay |
| Verdict | NOT EVALUABLE on any T-gate failure; the §6.5 table; qualifiers; wording filled; forbidden phrases absent; **missing or mismatching comparator label refused** |
| Shortcut | SD1–SD3 on constructed data with known answers; SD5 equals the S0 functions on the same arrays |
| T3 / freeze | missing, duplicate or cross-fold rows fail T3; freeze write-once, different content refused, tamper detected; C/X refused before and after tamper |
| Export / replay | synthetic records → export → `replay.py` reproduces evaluation exactly (small B); replay imports neither `metrics` nor `evaluate` |
| Runner / approval | experiment blocked without a record; wrong spec, package, design, A1 or T2 hash refused; T2 not PASS refused; wrong environment refused; orchestrator stdlib-only; resume skips verified units and stops on a hash mismatch (stub child) |
| Reproducibility | evaluation run twice gives byte-identical JSON |

**After implementation, I will run only:**
* the test suite;
* the integrity checker;
* the package build;
* hash checks confirming T1/T2 outputs, design documents and approval records are unchanged.

## 5. Decisions needed from you (recommendation first)

| # | Question | Recommendation | Why it needs you |
|---|---|---|---|
| **D1** | SD3 propensity: design §7.1 says "out-of-fold propensity from the 17 measures"; S0 used only the 3 matching statistics | Follow the design text: 17 measures, clean A/F, StandardScaler + LR(C = 1, max_iter 2000) as S0, out-of-fold over the **F1 outer folds** (sha256 rule) instead of sklearn `GroupKFold`; overlap weights e(1−e). Fitted only inside the approved experiment; 5 small fits, seed-independent | the design under-specifies the method; SD3 is descriptive, but the choice should be fixed before running |
| **D2** | LOGO salts beyond the stated inner salt | inner `aawf_f3\|logo\|<g>`, per-fold selection `…\|sel<j>`, outer-head selection `…\|sel`, F2 level 1 `…\|f2`, F1 references `…\|l1` | design §5.5 names only the inner salt |
| **D3** | B-LOGO needs its own clean level-0 fits (clean heads on two generators). The dry-run plan counts D-LOGO only | Add B-LOGO: +1,485 fits per seed (+4,455 total) | corrects the P5 fit count |
| **D4** | Final models on all 119 photos for C/X (§5.3, §8 "written to the freeze") | Implement `fit_final_arm` for the five non-held-out arms (B, D, D_half, B_pool, D_pool; D-AVG from D), F2 `fit_final` convention: +2,475 fits per seed. LOFO/LOGO get no final models. Alternative: defer final models and the freeze's model section to a later step | adds fits; affects what the freeze contains |
| **D5** | G10 calibration Platt (a fit) | Fit in the experiment process on cross-fitted level-1 OOF RF@0.05 scores pooled over K_train (frozen `FU.fit_platt`); record the parameters so evaluation and replay are fit-free | design §5.3 says "inner out-of-fold fused scores"; this is my reading |
| **D6** | G8 "each head alone at its own ROB05" | Use the frozen F2 single-detector methods R1 (CLIP) and R2 (DINOv2): calibrated head score with its own cross-fitted ROB05. Already produced by `predict`; only their level-1 OOF needs recording | interpretation |
| **D7** | T0(b) "test-candidate ids are absent" (the design promises a refusal via `frozen_test_split.json`; not implemented, see readiness P6) | **Leave to P6** (documented as the partition guard, which is effective). Alternatively, implement an id-only check that reads the id list, never images or features | reading that file touches reserved-data metadata; your call |
| **D8** | Level-1 code path for LOFO (restricted conditions, including a missing jpeg or noise cell in the condition estimator) cannot be exercised before execution under the no-fit test policy | Accept: static review of the frozen code (done: absent conditions are skipped) plus fake-level-1 tests. Any failure at run time stops the unit (fail closed, NOT EVALUABLE for G6), never silently | residual risk you should know about |
| **D9** | B-arm consistency with T2 (readiness P3) | Implement the comparison function in P1 (F3 B outputs vs `data/f3_runs/t2/`), **not** wired as a gate; whether it becomes a pre-registered gate is decided in P2/P3 | keeps P1 within scope |

## 6. Deliverables after implementation

* **Code and tests** as listed in §2.
* **Package:** rebuilt package (new sha); previous package preserved.
* **Integrity checker:** updated, with results.
* **Records:** a dated note in `docs/AAWF_F3_GUIDE.md`, and `reports/AAWF_F3_P1_COMPLETION_REPORT.md` containing:
  * files changed;
  * test results;
  * corrected fit counts;
  * remaining limitations;
  * explicit statements that nothing was fitted or executed and that no approval record was created.
* **Then I stop** for your review before P2.
