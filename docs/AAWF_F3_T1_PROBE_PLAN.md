# AAWF-F3 T1 environment probe: execution plan (2026-11-30, NOT EXECUTED)

**Status.** Plan only; awaiting written approval.
* No probe code has been written yet.
* Nothing has been fitted.
* No `data/f3_runs/` directory exists.

**Purpose.** Learn whether, and in which pre-declared setting, the prepared environment `envs/f3_t2_py313` reproduces F1's stored level-0 scores. This decides how T2 can be run. **The probe itself is not T2** and produces no T2 result and no freeze.

## 1. Scope (development data only)

| Item | Value |
|---|---|
| Seed | crop seed **0** only |
| Outer fold | F1 outer fold **0** (`F1.folds(groups, 5, "outer")[0]`): **95 training photos, 24 test photos** of the 119 S photos |
| Arm | F1 clean-trained recipe only (= F3 arm B level 0). No degradation-trained heads |
| Features loaded | S features of seed 0 (`inputs.load_s_inputs(0)`, S-scope hash-verified against the F1/F2 review records), all 18 S conditions (K_train and K_unk degradations of S photos), views Vg/Vn, backbones clip/dino |
| Photo list | the run-3 manifest S rows (`inputs.s_photos()`); non-S rows discarded on read |
| Not loaded | validation (C), FLUX (X), TGIF (E), Tier B, the 28 reserved photos, the duplicate folder (all refused by `guard_path`) |

## 2. Fits: exact counts

All fits are `K9.make_model(C)` = StandardScaler + `LogisticRegression(lbfgs)`, through `FitGuard("t1_env_probe")`.

| Component | Composition | Fits |
|---|---|---|
| Inner level-0 cross-fit (`level0_cross`, salt `inner\|0`) | 4 inner folds × 3 detectors × [recipe selection: 4 selection folds × 8 candidates (2 views × 4 C) = 32, plus 1 final head] = 4 × 3 × 33 | **396** |
| Outer level-0 heads (`fit_detector`, salt `sel\|0`) | 3 detectors × (32 selection + 1 final) | **99** |
| **Per configuration** | | **495** |
| **All 6 configurations** | 6 × 495 | **2,970** |

* **Not fitted:** level-1 fusion, calibration (Platt), condition estimator, threshold estimation, any degradation-trained head.
* **"495" in my previous report meant per configuration.**

## 3. Configurations (pre-declared; fixed run order)

| Order | ID | OpenBLAS kernel (`OPENBLAS_CORETYPE`) | Threads (`OPENBLAS_NUM_THREADS` = `OMP_NUM_THREADS` = `MKL_NUM_THREADS`) |
|---|---|---|---|
| 1 | `k-sky_t1` | SkylakeX | 1 |
| 2 | `k-has_t1` | Haswell | 1 |
| 3 | `k-sky_t2` | SkylakeX | 2 |
| 4 | `k-has_t2` | Haswell | 2 |
| 5 | `k-sky_t8` | SkylakeX | 8 |
| 6 | `k-has_t8` | Haswell | 8 |

**Fresh process per configuration.**
* Each configuration runs in a **new** `envs/f3_t2_py313/Scripts/python.exe -I` process. The variables are set in the child's environment **before** Python starts, so nothing can leak between runs.
* The parent orchestrator does not import numpy, scipy or scikit-learn.
* The comparison (§5) runs in a separate fresh process after all six children finish.

**Verification of the active kernel and threads** (in each child, after import and **before** any data is loaded):
1. `threadpoolctl.threadpool_info()` must report, for **both** OpenBLAS libraries (numpy's and scipy's), `architecture` equal to the requested kernel and `num_threads` equal to the requested count. The OpenMP (`vcomp`) pool must report the requested count.
2. Record the BLAS micro-check digests (as in `env_check.py`) and the full fingerprint.
3. Repeat check 1 after the last fit and record it.

A mismatch marks the configuration **INVALID** (no fits are run). It is reported, not silently repaired. The mechanism was checked on 2026-11-30 (no data, no fitting): all six settings were reported correctly (`reports/AAWF_F3_ENVIRONMENT_RECONCILIATION.md` §6).

## 4. Reference arrays (stored F1 outputs, development, read-only)

| Reference | File | sha256 | Compared quantity |
|---|---|---|---|
| Outer level-0 scores | `data/incoming/aawf_fusion_p1/S/zout_s0.npz` | `b99a0ac6…7c8` | 168 keys `det\|cond\|type` (3 detectors × their conditions and types), each restricted to the **24 fold-0 test positions** → **4,032 values** (all finite) |
| Cross-check | `data/incoming/aawf_fusion_p2/S/zout_s0.npz` | byte-identical to the above | asserted identical before the comparison |
| Recipe choices | `data/incoming/aawf_fusion_p1/S/folds_s0.json`, entry `fold 0` | `2daaa12b…861` | `recipes_outer` (3 view/C choices) and `recipes_inner` (12 choices: 4 inner folds × 3 detectors) → **15 choices** |

**Limitation.**
* F1 did not store the inner level-0 out-of-fold scores (the level-1 inputs) or the full-precision selection AUC tables.
* For the 396 inner fits, the probe can compare only the **recipe choices** with F1.
* The probe also compares inner scores and AUC tables **across the six configurations** (internal consistency). Their agreement with F1 can only be tested indirectly in T2 (weights, thresholds, decisions).

## 5. Pre-declared decision rule (per configuration)

**Quantities computed:**
* `R` = the 15 recipe choices equal to F1, true or false;
* `d` = max |probe − F1| over the 4,032 values;
* `bits` = byte equality of the float64 arrays at those positions;
* `ord` = for each of the 168 keys, the ordering of the 24 test scores (stable argsort) equals F1's.

| Tier | Definition |
|---|---|
| **A. Bit-exact** | `R` and `bits` (hence `d = 0`) |
| **B. Numerical within tolerance** | `R`, not `bits`, and `d ≤ 1e-9` (absolute; the tolerance pre-specified for T2 in design v5 §6.1a) |
| **C. Decision-level candidate only** | `R`, `1e-9 < d ≤ 1e-6` (F2's own stage-0 tolerance), and `ord` for all 168 keys. Called a *candidate* because decisions exist only after level 1; whether decisions and counts are identical can only be established by T2 (check V4) |
| **D. Failed** | anything else: any recipe differs; or `d > 1e-6`; or any ordering change; or a non-finite value where F1 is finite; or a run error |
| INVALID | kernel or thread verification failed, or an input hash mismatch. Not a reproduction result; reported |

* **Also reported (descriptive, not used to classify):** max relative difference; the number of values with any difference; per-detector `d`; the configuration × configuration agreement matrix (are configurations bit-identical to each other?).
* **Probe outcome:** the best tier achieved by any valid configuration.

**Model-selection ties.**
* **Rule.** The frozen F1 rule is used unchanged: highest pooled inner AUC rounded to 10 decimals; ties go to the smaller C, then to Vg.
* **Records.** The probe records the full-precision 8-candidate AUC table for each of the 15 selections in every configuration. A selection is flagged **near-tie** when its best and runner-up AUCs differ by less than 1e-8 before rounding.
* **Mismatches.** A recipe that differs from F1 classifies the configuration as **Failed**, whether or not it is a near-tie. The report states whether each mismatch coincided with a near-tie.
* **No re-ranking.** No tie-break is changed or re-chosen after seeing results.

## 6. Pre-declared choice of the preferred configuration

1. Highest tier (A > B > C; D and INVALID are never preferred).
2. Among configurations in the same tier, the **fixed order of §3**: single thread first, SkylakeX before Haswell.
   * Single thread removes the thread-partitioning dependence demonstrated by the micro-check.
   * SkylakeX is the kernel OpenBLAS selects automatically on this CPU (no override).
   * Within a tier, the magnitude of `d` is **not** used, so selection does not chase noise below the tolerance.
3. If the tied configurations are bit-identical to one another, the choice is immaterial; the report says so.

**Pre-registration.**
* Before the first child starts, the orchestrator writes `data/f3_runs/env_probe/probe_plan.json` containing the configurations and order, the reference hashes, the tolerances, the tier definitions, the tie flag and the preference order.
* The sha256 of `probe_plan.json` is stored in the approval record.
* The comparison script reads every threshold from that file only.

## 7. Consequences (no automatic progression)

| Probe outcome | Next request to you |
|---|---|
| A | T2 approval in the preferred configuration (laptop, prepared env); expect T2 numerical exactness |
| B | T2 approval on the laptop; T2 reported against the 1e-9 tolerance |
| C | your choice between laptop T2 under the decision-level fallback ("numerical exactness not established") and options B/C of the environment report (WSL2, Colab), each needing approval |
| D (all configurations) | laptop not suitable for T2; same choice of WSL2 or Colab |

After the probe, I stop and report. T2 is not started.

## 8. Outputs, approval, integrity

**Outputs** (new `data/f3_runs/env_probe/` only):
* `probe_plan.json` (+ `.sha256`);
* per configuration:
  * `config_<ID>.json`: fingerprint, threadpool checks, micro-check digests, recipes, AUC tables, timings;
  * `zout_fold0_<ID>.npz`: 168 × 24 outer scores;
  * `zin_fold0_<ID>.npz`: inner out-of-fold scores, for cross-configuration comparison;
* `comparison.json`, `PROBE_REPORT.md`.

**Not saved:** fitted model objects. **Not touched:** historical F1/F2 outputs.

**Approval record:** `experiments/aawf_f3/approvals/t1_env_probe.json`, citing your written approval, the plan sha256, and operation `t1_env_probe` (`FitGuard` allows only that operation).

**Code still to write** (no fitting):
* `aawf_f3/probe.py` (orchestrator, child, comparison) and a runner stage `probe`;
* a fit-free stub test;
* a package rebuild (new package hash).

If you prefer to review the code before it runs, approve implementation and execution separately.

**Integrity script:** `verify_no_execution.py` currently fails if `data/f3_runs` exists. It will be amended to allow only `data/f3_runs/env_probe/` together with `approvals/t1_env_probe.json`, with all other checks unchanged and still development-only.

**Runtime:** small CPU logistic regressions; estimated 5–15 min per configuration (under 1.5 h total; the 8-thread runs are not necessarily faster).

---
**Implementation note (2026-11-30).**
* Implemented as `experiments/aawf_f3/aawf_f3/probe.py` (package `111883018e97…94a6c0`). Plan sha256 `44bf52ca5dcfe7242f1133cf93e87e07e59a9eb9c074946edf718c24de86bf3b`.
* Tiers, tolerances, configurations, order and rules are unchanged.
* **Safeguards added**, all within the INVALID/D definitions above:
  * a lock-version mismatch or a failed threadpool re-check makes a configuration INVALID;
  * input verification runs once in its own fresh process before the children (a mismatch aborts);
  * a missing child output is classified D;
  * extra outputs `inputs_verification.json` and `run_log.json`.
* **NOT EXECUTED.** See `reports/AAWF_F3_T1_PROBE_IMPLEMENTATION.md`.
