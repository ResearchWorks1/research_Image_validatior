# AAWF-F3 T2 reproduction: result (2026-11-30)

**Final verdict (pre-registered rules): PASS (reproduced at decision level; numerical exactness not established).**
* T1 gate (amendment A1 rev. 2): **decision level** in all 3 seeds × 5 folds.
* T2: **decision level** in all 3 seeds.
* **Not bit-exact:** neither T1 nor T2 reproduced exactly; no "exact" claim is made.

## Execution

| Item | Value |
|---|---|
| Approval | `experiments/aawf_f3/approvals/t2_reproduction.json` (sha `abf50412…`): T2 only, gate `amendment_A1`, amendment `docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md` (`c007c99d…`) |
| Spec / package | `1383f4b7…af5b` / `c24530e3…0106` |
| Pre-execution checks | all passed: package = working tree; spec; design v5 + A1 rev 1 + rev 2; 13 references + S-scope inputs (F1 93, F2 41); 24 T1 outputs; integrity 33/33; no prior T2 outputs |
| Command | `python -m aawf_f3.runner t2` (orchestrator in `envs/f3_t2_py313`), once; exit 0 |
| Processes | verify 0.5 s → seed 0 469.7 s → seed 1 442.6 s → seed 2 478.0 s → report 2.5 s (all rc 0; about 23 min total) |
| Configuration | `k-sky_t1`: `OPENBLAS_CORETYPE=SkylakeX`, 1 thread. Verified before and after fitting in every seed: numpy's and scipy's OpenBLAS SkylakeX / 1 thread, OpenMP 1 thread. Versions = lock (Python 3.13.17; numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1). Orchestrator loaded no numerical library |
| Fits | level 0: 2,475 per seed (as expected); F2 level 1 per outer fold. Nothing else (no F3 arm, no leakage model) |
| INVALID / ERROR / missing | none |

## T1 gate, full scope (3 seeds × 5 outer folds)

| Seed | Recipe choices identical (75 per seed: 15 outer + 60 inner) | Byte-identical | Values differing | max \|Δ zout\| | Per detector D1 / D2 / D3 | Non-finite | T1 |
|---|---|---|---|---|---|---|---|
| 0 | **75/75** | no | 17,898 / 19,992 | 5.3512749786932545e-14 | 1.07e-14 / 5.33e-15 / 5.35e-14 | 0 | decision |
| 1 | **75/75** | no | 17,599 / 19,992 | 1.4210854715202004e-14 | 1.42e-14 / 8.22e-15 / 1.55e-15 | 0 | decision |
| 2 | **75/75** | no | 18,216 / 19,992 | **8.733287426565539e-10** | 2.52e-13 / 2.92e-13 / **8.73e-10** | 0 | decision |

**Note on seed 2 (reported, not reinterpreted).**
* Max |Δ| = 8.73e-10 is **within** the 1e-9 tolerance, but only by about 13 %. It is about 10⁴ times larger than in seeds 0 and 1.
* **Where.** It is confined to detector **D3 (aligned CLIP), outer fold 1**, at photo positions 7, 19 and 114 (56 arrays exceed 1e-12; all D3, all fold 1).
* **The fit involved.** That head's recipe is `Vn|10.0` (C = 10, the weakest regularisation in the grid), identical to F1. Its selection was not a near-tie (margin 4.4e-4 between `Vn|10.0` 0.636011 and `Vn|1.0` 0.635568).
* **Interpretation (inference, not tested).** A weakly regularised fit is the least well-conditioned, so last-bit differences are amplified more during L-BFGS.
* **Downstream.** Per design v5 R7, D3 does not enter the RF fusion weights (which act on D1/D2). Consistent with that, seed 2's T2 scores agree to 1.96e-13.

**Near-ties:**
* All near-ties are exact ties (margin 0.0), each resolved by the frozen tie-break to the **same recipe as F1**:
  * seed 0: `inner|0|sel1|D1`, `inner|1|sel2|D1`, `sel|1|D1` (an outer head), `inner|3|sel1|D1`;
  * seed 1: `inner|2|sel0|D1`, `inner|3|sel3|D2`;
  * seed 2: `inner|3|sel2|D1`.
* No recipe mismatch anywhere.

## T2 checks (design v5 §6.1a, unchanged)

| Check | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Weights exact (RF@0.05, RF; 5 folds) | **yes** (10/10) | **yes** | **yes** |
| **V1** τ₁₀ = stored `thr_ROB10` exactly | **no**: max \|Δτ₁₀\| 2.95e-14 | **no**: 8.10e-15 | **no**: 7.93e-14 |
| V1 within the fallback tolerance (≤ 1e-9) | yes | yes | yes |
| **V2** independent τ₀₅ and τ₁₀ recomputation identical | **yes** (all folds, both methods) | **yes** | **yes** |
| **V3** τ₀₅ inside the stored decision-implied interval | **yes** (10/10) | **yes** | **yes** |
| Row order = stored F2 rows (4,284) | yes | yes | yes |
| Per-row scores max \|Δ\| (RF@0.05, RF) | 1.69e-14 | 3.38e-14 | 1.96e-13 |
| **V4** decisions identical (`RF@0.05\|ROB05`, `RF\|ROB05`, `RF\|ROB10`) | **yes**, 0 mismatches | **yes**, 0 | **yes**, 0 |
| **V4** confusion counts identical (3 keys, K_train + K_unk, per condition) | **yes** | **yes** | **yes** |
| `check_T2` status | decision level | decision level | decision level |

**Exact vs decision-level.**
* Exact reproduction would need V1 exact and every score exact. Neither holds: τ₁₀ and the scores differ in the last bits.
* The pass rests on the pre-specified fallback: differences ≤ 1e-9, with weights, V2, V3 and V4 all holding.
* The reconstructed ROB05 thresholds are therefore labelled "**reconstructed, decision-consistent; numerical exactness not established**" (§6.1a item 5).

**Per-fold thresholds and weights.** Recorded in `T2_RESULT.json` (`fold_detail`). For every seed, fold and method: τ₁₀ new and stored agree to ≤ 7.9e-14; τ₀₅ equals its independent recomputation; τ₀₅ lies inside its interval; decision mismatches are 0.

Example rows (seed 0, RF@0.05):

| Fold | Weights | τ₁₀ (new = stored to 1e-13) | τ₀₅ (reconstructed) | Interval (lo, hi] |
|---|---|---|---|---|
| 0 | 0.05 / 0.95 | 0.434182370214 | 1.228522488334 | (1.212778, 1.273544] |
| 1 | 0.40 / 0.60 | 0.919755952919 | 1.309127302802 | (1.303767, 1.319975] |
| 2 | 0.20 / 0.80 | 1.041894078780 | 1.839879082850 | (1.799563, 1.936800] |
| 3 | 0.27 / 0.73 | 0.614442430697 | 0.827735627269 | (0.826625, 0.834689] |
| 4 | 0.19 / 0.81 | 0.770452287040 | 1.404043993420 | (1.395284, 1.437280] |

## What this permits

* **Comparator available.** T2 passed under the pre-registered fallback. The comparator B-RF05 (= stored F2 `RF@0.05|ROB05`) and its reconstructed per-fold ROB05 thresholds are available for F3.
* **Required label.** Every use must carry: "reproduced at decision level; numerical exactness not established".
* **Next step needs separate approval.** It would be the F3 experiment (approval record `f3_experiment.json`; arms D, D_half, *_pool, LOFO, LOGO).
* **Pending decision for you.** Whether to accept seed 2's narrow margin as it stands (it passes the rule), or to examine it further before F3. The rule was not changed and no re-run was made.
* **Not started:** F3, S1, Colab, CP2, Phase 3, blockchain. No freeze was written.

## Outputs (all preserved)

* `data/f3_runs/t2/`: 18 files (hashes in the delivery message).
* The tool's own console capture contains only `exit 0`. Nothing was written outside the approved folder.
* Integrity checker after execution: **33/33 PASS** (T2 outputs recognised under the valid approval; T1 outputs, design documents, references and the duplicate folder unchanged).

---
**Correction note (2026-11-30, seed-2 sensitivity review).**
* The seed-2 note above says the discrepancy is "at photo positions 7, 19 and 114". Those are only the positions holding the per-array **maxima** (36, 18 and 2 of the 56 D3 arrays).
* **Actual scope:** all **24** outer-test photos of fold 1 differ in all 56 D3 arrays, by 2.2e-10 to 8.7e-10. This is a whole-head effect of the seed-2, fold-1 D3 outer head.
* **Unchanged:** the maximum (8.73e-10), the verdict and all T2 checks.
* Details: `reports/AAWF_F3_T2_SEED2_SENSITIVITY_REVIEW.md`.
