# AAWF-F3 guide: laptop dry run and approval-gated stages (implementation preparation, 2026-11-30)

> **Public clone note:** This guide's dry run and experiments require local
> research data and generated resources that are not included. It is not a
> standalone fresh-clone procedure; see
> [`RUNNING_RESEARCH.md`](RUNNING_RESEARCH.md).

**Design:** `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md` (v5). **Package:** `experiments/aawf_f3/dist/aawf_f3_package.zip` (sha256 in `aawf_f3_package.sha256`).

## Stages

| Stage | Command (from `experiments/aawf_f3`) | Fits models? | Status |
|---|---|---|---|
| Tests | `../../.venv/Scripts/python.exe -m aawf_f3.tests_f3` | **no** (fit-free stub, synthetic data) | approved; run |
| Dry run | `../../.venv/Scripts/python.exe -m aawf_f3.runner dryrun` | **no** | approved; run |
| T1/T2 reproduction | `python -m aawf_f3.runner t2` | **yes** (B arm = F2 S stage) | **blocked**: needs `approvals/t2_reproduction.json` + the pinned environment |
| F3 experiment | `python -m aawf_f3.runner experiment` | **yes** | **blocked**: needs `approvals/f3_experiment.json` and a passed T2 |
| C/X second looks | — | no (frozen inference) | not implemented; after the F3 freeze only |

## What the dry run does (no fitting)

1. **Config:** writes the config hash (design v5 constants, criteria G1–G10, comparator `RF@0.05|ROB05`, pinned environment).
2. **Environment:** reports the installed versions against the pin (Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1, scipy 1.16.3).
3. **Inputs:** hash-verifies **S-scope** inputs only, against the F1/F2 review records, plus the frozen F2 package (027a427e…). Validation (C), FLUX (X) and TGIF (E) files are excluded and refused by `guard_path`; the duplicate folder is refused.
4. **Photos and folds:** builds the 119 S photos from the run-3 manifests (non-S rows discarded) and checks that the F1 outer fold map recomputed from photo ids equals the stored F2 per-row folds, for every seed.
5. **Features:** loads S features (3 seeds) for shape and finiteness checks only.
6. **Fit plan and audit:** enumerates every level-0 fit of every arm (primary, sensitivity, LOFO, LOGO) and asserts fold isolation (training photos ⊂ outer-training, no outer-test photo, conditions ⊂ K_train, held-out family/generator excluded).
7. **T2 targets:** extracts the T2 targets from the stored F2 outputs (weights, `thr_ROB10`, decisions, counts) and computes the decision-implied ROB05 intervals.
8. **Guards:** runs the guard self-tests (real fitting blocked; protected paths refused; reserved conditions refused).
9. **Approval request:** writes the report required before the first fitting operation.

**Outputs:** `data/f3_dryrun/dryrun_report.json`, `data/f3_dryrun/fit_plan.json`.

## Before T2 can run (needs your approval)
* An approval record (format in `experiments/aawf_f3/approvals/README.md`).
* A pinned environment. The laptop venv does **not** match the pin (Python 3.11.9, scikit-learn 1.9.1, scipy 1.17.1), so bit-exact T2 is not expected on the laptop.
* Data paths for a non-laptop layout. The package currently assumes the repository layout for `data/`. Configurable paths will be added with the T2 stage (not part of this delivery).

---
**Correction note (2026-11-30).**
* The versions in "Before T2 can run" (3.11.9 / 1.9.1 / 1.17.1) are those of the laptop project `.venv`, **not** of F2. The T2 pin remains the F2 run environment (3.13.18 / 2.4.6 / 1.16.3 / 1.6.1).
* An isolated prepared environment now exists (`envs/f3_t2_py313`, CPython 3.13.17; see `reports/AAWF_F3_T2_ENVIRONMENT_REPORT.md`). Bit-exactness there is still unestablished.
* The proposed T1 environment probe is specified in `docs/AAWF_F3_T1_PROBE_PLAN.md` (not approved, not run).
* Original preserved in `AAWF_F3_GUIDE_v1.md`; see `reports/AAWF_F3_ENVIRONMENT_RECONCILIATION.md`.

**Stage added (2026-11-30): T1 environment probe**
* Command: `python -m aawf_f3.runner probe`.
* Fits models: **yes**, 2,970 level-0 fits.
* Status: **implemented, blocked**. It needs `approvals/t1_env_probe.json` with `plan_sha256` `44bf52ca…bf3b`.
* Details: `docs/AAWF_F3_T1_PROBE_PLAN.md` and `reports/AAWF_F3_T1_PROBE_IMPLEMENTATION.md`.

**Stage implemented (2026-11-30): T2 reproduction**
* Command: `python -m aawf_f3.runner t2`; module `aawf_f3.t2run`; configuration `k-sky_t1`.
* Fits models: **yes** (arm B, 3 seeds).
* Status: **implemented, blocked**. It needs `approvals/t2_reproduction.json` with `spec_sha256` `6666deeb…f5fe` and `t1_gate`.
* Amendment A1 (`docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1.md`) is PROPOSED, not approved.
* Details: `reports/AAWF_F3_T2_IMPLEMENTATION.md`.

**Stage implemented (2026-11-30, P1): F3 experiment**
* Command: `python -m aawf_f3.runner experiment`; module `aawf_f3.f3run`; configuration `k-sky_t1`; outputs `data/f3_runs/experiment/` only.
* Fits models: **yes** when approved. 77,220 level-0 fits (25,740 per seed), 5 propensity fits, and level-1 fits per outer fold.
* Status: **implemented, blocked**. It needs `approvals/f3_experiment.json` with `spec_sha256` `c0a4e67e…c168e`, `package_sha256` and `"configuration": "k-sky_t1"`. No such record exists (P7).
* New modules: `evaluate`, `shortcut`, `export`, `freeze`, `replay`, `f3run`, `testkit` (tests only).
* T2 code path: `level0`/`pipeline` defaults are unchanged (golden test `t_p1_default_paths_unchanged`).
* Details: `docs/AAWF_F3_P1_IMPLEMENTATION_PLAN.md`, `reports/AAWF_F3_P1_COMPLETION_REPORT.md`, `reports/AAWF_F3_P1_FIT_COUNTS.csv`.
* Earlier entries in this guide predate T2 execution. Current status: the T1 probe and T2 were approved and executed. T2 is PASS at decision level, and A1 revision 2 is approved.
