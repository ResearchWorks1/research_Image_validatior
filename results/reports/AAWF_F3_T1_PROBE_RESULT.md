# AAWF-F3 T1 environment probe: result (2026-11-30)

**Execution:**
* Command: `python -m aawf_f3.runner probe` (orchestrator in `envs/f3_t2_py313`), executed once.
* Approval: `experiments/aawf_f3/approvals/t1_env_probe.json` (sha `21bcbb19…`), scoped to the T1 probe only.
* Plan sha `44bf52ca…bf3b`; package `11188301…6c0`.
* Fits: 2,970 level-0 logistic regressions (6 × 495; seed 0, outer fold 0, clean arm B, development S features only).
* Not done: T2, level-1, calibration, estimator, fusion, F3 experiment.

**Pre-execution checks (all passed):**
* package hash; working-tree modules equal to the package;
* plan hash;
* frozen S-scope inputs: F1 93 and F2 41 files, plus the F2 package;
* three reference hashes;
* no prior approval and no `data/f3_runs`;
* integrity check 30/30.

## Probe outcome: **tier B, numerical reproduction within tolerance** (preferred configuration `k-sky_t1`, chosen by the pre-declared rule)

| Config | Kernel / threads, verified before and after the fits (both OpenBLAS, OpenMP) | Fits | Recipes (15) | Byte-identical | max abs diff | max rel diff | Values differing | Order (168 keys) | Tier |
|---|---|---|---|---|---|---|---|---|---|
| k-sky_t1 | SkylakeX/1, SkylakeX/1, 1 ✓ ✓ | 396 + 99 = 495 | 15/15 equal | no | 4.558853294867049e-14 | 5.75e-12 | 3,739 / 4,032 | equal | **B** |
| k-has_t1 | Haswell/1, Haswell/1, 1 ✓ ✓ | 495 | 15/15 | no | 4.599098879509711e-14 | 5.77e-12 | 3,685 / 4,032 | equal | **B** |
| k-sky_t2 | SkylakeX/2 ✓ ✓ | 495 | 15/15 | no | 4.558853294867049e-14 | 5.75e-12 | 3,739 | equal | **B** |
| k-has_t2 | Haswell/2 ✓ ✓ | 495 | 15/15 | no | 4.599098879509711e-14 | 5.77e-12 | 3,685 | equal | **B** |
| k-sky_t8 | SkylakeX/8 ✓ ✓ | 495 | 15/15 | no | 4.558853294867049e-14 | 5.75e-12 | 3,739 | equal | **B** |
| k-has_t8 | Haswell/8 ✓ ✓ | 495 | 15/15 | no | 4.599098879509711e-14 | 5.77e-12 | 3,685 | equal | **B** |

* **Per detector, max abs diff:**
  * SkylakeX: D1 8.88e-15, D2 2.22e-15, D3 4.56e-14;
  * Haswell: D1 5.33e-15, D2 1.78e-15, D3 4.60e-14.
* **Validity:** INVALID 0; Failed 0; non-finite values 0. All packages matched the lock (Python 3.13.17; numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1).
* **Exact selection tie:** in all six configurations, selection `inner1|D1` had an **exact tie** (margin 0.0) between its best and runner-up candidates. The frozen tie-break (smaller C, then Vg) chose `Vn|0.01`, the same recipe as F1. No recipe mismatch occurred at a near-tie.
* **Thread count has no effect:** for each kernel, the 1-, 2- and 8-thread runs are byte-identical (zout, inner scores, AUC tables). The kernel matters: SkylakeX and Haswell differ in the last bits of the scores, but their AUC tables are identical.
* **Preference rule:** all six are tier B, so the fixed order selects `k-sky_t1`. "Choice immaterial" is **false**, because the two kernels are not byte-identical to each other.
* **Comparison with the micro-check:** the BLAS micro-check digests vary with threads (`Xw`) and kernel (`XtX`), as seen before. The level-0 fits nevertheless do not depend on the thread count.

## What this permits (plan §7)

* **Reproduction level.** The prepared laptop environment reproduces F1's level-0 scores to about 5e-14 with identical recipe choices, but **not bit-exactly**.
* **Next request: T2 on the laptop,** in `k-sky_t1`, reported against the pre-specified 1e-9 tolerance and the decision-level checks (V1–V4).
* **Bit-exactness is not shown.** For V1 ("stored ROB10 reproduced exactly"), exact equality is not expected. The design's fallback wording applies whenever only the tolerance or decision checks pass.
* **Limits:**
  * one seed and one outer fold;
  * level 1 not exercised;
  * a recipe flip at an unexamined near-tie in another fold remains possible. T2 compares all folds' recipes, weights, thresholds and decisions.
* **Still requires your separate approval:** T2, the F3 experiment and anything else.

## Outputs (all preserved; nothing overwritten)

**Location:** `data/f3_runs/env_probe/`, 24 files; sha256 in the delivery message.

**Extra console capture:** `data/f3_probe_orchestrator_console.txt` (contains only `exit 0`; sha `28d3b9e8…`). It lies outside the approved folder: I redirected the console there when launching. It is preserved, not moved.

**Integrity checker after execution:** 30/30 PASS (probe outputs recognised with the valid approval; all development-file hashes unchanged; duplicate preserved and untracked).
