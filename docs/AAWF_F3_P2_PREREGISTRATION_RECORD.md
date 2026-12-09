# AAWF-F3 P2: pre-registration record

**Date:** 2026-12-01
**Accepted by:** project owner (written acceptance in the Claude Code session, 2026-12-01: decisions P2-D1 to P2-D11, including the stated qualifications and limitations)
**Prepared from:** `docs/AAWF_F3_P2_PREREGISTRATION_REVIEW.md` (sha256 `7507495e4fd6369e3a061a9c49a237c75e88ff516f334741361f86cc609502f9`) and `docs/AAWF_F3_P2_D8_D9_CLARIFICATION.md` (sha256 `52db93eccd6bf2c3a35676ee9a46cb4431667d6d6e14082eb7c5b91e539c1e75`)

**What this record does:** closes the F3 pre-registration (prerequisite P2).

**What it does not do:**
* **It authorises no execution:** no F3 experiment, T1, T2, or any scientific model fitting.
* **It creates no approval record.**
* P3, P5 and P6 remain separate stages. **P7 is the final execution authorisation.**
* It changes no design, amendment, criterion, threshold, power figure, configuration, specification, code, package or historical record.

## 1. What is locked (verified 2026-12-01 immediately before writing)

| Item | Path / function | sha256 |
|---|---|---|
| F3 design v5 | `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md` | `d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba` |
| Amendment A1, revision 2 (T1 decision-level gate) | `docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md` | `c007c99dab127681933bc309527d8ab7c66127a87ba6eb96b1f8def9bdd4ea74` |
| **F3 configuration / criteria hash** | `aawf_f3.core.config_sha256()` | **`9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296`** |
| Power simulation (authoritative, §9.5) | `experiments/f3_design/simulate_f3_criteria_v5.py`; `data/design_sims/aawf_f3_criteria_sim_v5.json`; `.txt` | `8ee63eaa74ece30f013921ad77c8517028a6fb3a0f5e92a3123aa9f6a4fe6878`; `e850c4682123c7498a2c2725568612ca6bf6463332dccb33a56098136bea31e0`; `f4fb96b426471a0df6fe2d6bc68840ddf05fe07f47f8e007b8f61bf18964cd0e` |
| Comparator reproduction (T2) | `data/f3_runs/t2/T2_RESULT.json`; `experiments/aawf_f3/approvals/t2_reproduction.json` | `cbd5ca55105f3ddb09342d0e2b7e037beb9b81dc6652c59ac65618de8a5d6573`; `abf50412d1dbfaa37e59432a4588f8a954409bb86220ba2ae0c08241aae3b1fe` |

**Recorded for reference, not locked by P2** (P2-D11 below):

| Item | Value | Note |
|---|---|---|
| Current F3 experiment specification | `66dc2c8907fc00e27d71b6d47e64647e4f5408c3a32ee4898d5aabc9d671b837` (`aawf_f3.f3run.spec_sha256()`) | expected to change in P3/P5/P6 |
| Current package | `8742915f92079e73644319cb2c0ab21e51c62a85462cd6969ec6e92c83566ead` (working tree = package) | expected to change in P3/P5/P6 |
| Amendment A1 revision 1 | `eefd778f34fc671383bee94fcd9f2dd90217963262d27c4db5d657e8fdfd90c6` | preserved, **not accepted** |

**Threshold check:** the decision thresholds (`aawf_f3.exact.THRESHOLDS`) equal `core.CRITERIA` value by value (`criteria_decimal_check()`: ok).

## 2. Accepted decisions (all eleven)

**P2-D1. Protocol.**
* Design v5 (`d37a044b…`) with amendment A1 revision 2 (`c007c99d…`) is the pre-registered F3 protocol.
* The historical status lines inside both files are preserved **unedited** and are superseded by this record. These are: design v5 header "DESIGN ONLY… not implemented", §6 "draft for approval; not frozen"; A1 rev. 2 header "PROPOSED (revision 2), NOT APPROVED".
* A1 rev. 2 was approved on 2026-11-30, as recorded in `t2_reproduction.json`.

**P2-D2. Comparator.**
* The primary comparator is **`RF@0.05|ROB05`** (B-RF05: weights and threshold both at α 0.05).
* `RF|ROB05` and `RF|ROB10` are **reference rows only**.

**P2-D3. Power.**
* The power statement of design §9.5 is accepted as stated, and **G1–G3 are unchanged** (option a). §9.5 is the authoritative pre-freeze simulation for G1–G3.
* **Qualification (accepted):** the simulation estimates **only the joint probability of G1–G3 passing**. It does **not** establish power for G4–G10, for the held-out-family (LOFO) arms or for the held-out-generator (LOGO) arms.
* **Preserved limitations:**
  * a Gaussian linear-shift score model;
  * imperfect calibration (synthetic AUC 0.957 vs the comparator's 0.940; achieved wFPR 0.051, min-TPR 0.363 against targets 0.056, 0.375);
  * the stressed regime is a pessimistic bracket, not a reproduction of the real data;
  * effect sizes are assumptions;
  * H2–H4 are not modelled, so Holm is only bracketed;
  * crop seeds may be more dependent than modelled;
  * synthetic data only.

**P2-D4. Secondary criteria and arms.** Accepted with **unchanged definitions**:
* secondary criteria G4–G10, their qualifiers and the §6.6 fixed wording;
* the LOFO and LOGO protocols (§5.5);
* the selection rule (F1 clean-AUC rule for both primary arms) with the pooled-K_train sensitivity arms (B_pool, D_pool);
* the clean-weighting arm D_half.

**P2-D5. Code interpretations.** Accepted:
1. G8 and G9 pass only if the mean difference is **greater than zero and** the hypothesis is **Holm-rejected**;
2. AUC is pooled across outer folds on the fused-score scale;
3. one bootstrap weight per photo is shared across the three crop seeds (and both arms);
4. SD1–SD5 are descriptive point estimates per seed.

**P2-D6. C and X.**
* C (validation) and X (FLUX) are **exploratory** and accessible **only after the freeze**; there is no criterion.
* The verdict is **FINAL only after the C/X part of T5 passes**. Until then it is **PROVISIONAL**.

**P2-D7. Comparator consistency gate (T2c).**
* F3's arm B must be consistent with the T2 outputs (`data/f3_runs/t2/`). Required:
  * **identical recipes**;
  * **identical decisions** on the three registered reference keys (`RF@0.05|ROB05`, `RF|ROB05`, `RF|ROB10`);
  * **maximum score difference ≤ 1e-9**, the registered T2/A1 tolerance.
* A mismatch makes the result **NOT EVALUABLE**.
* This is a **P3 implementation requirement**: a new gate; the specification will change.

**P2-D8. Interpretation conditions.** C1–C5 are accepted exactly as follows (verbatim, `reports/AAWF_F3_READINESS_REVIEW.md` §7):
> * **C1.** Report G1 as robustness on the **tested** degradations of held-out S photos. Generalisation only per G5–G7.
> * **C2.** No statement on FPR control for new photos (M6). C/X results are exploratory second looks at previously seen data.
> * **C3.** No shortcut or generator-evidence statement (§7.3 wording). The gate stays 0.65 and 0.8345 FAIL.
> * **C4.** NOT SUPPORTED is read as "not shown at this power" (§9.5). No "no effect" wording.
> * **C5.** Every result carries the decision-level comparator label (A1 rev. 2), and no claim of Tier B, CP2, Phase 3 or deployment readiness.

* **Application:** as in the D8/D9 clarification §1.2. The final F3 report must contain a **C1–C5 compliance table** giving, for each condition, the sentences that apply it and a yes/no check. The table is verified in the report's review.
* **Accepted clarification:** "numerical exactness not established" means **bit-for-bit numerical identity has not been established**. It does **not** remove or weaken the D7 requirement of a maximum score difference ≤ 1e-9.

**P2-D9. Output plan.** Accepted **as implemented** (D8/D9 clarification §2.1–§2.3).

| Stage | Files |
|---|---|
| Specification and verification | `f3_spec.json`/`.sha256`, `inputs_verification.json`, `run_log.json` |
| Raw results | `jobs/`, `units/`, `models/`, `propensity/` |
| Evaluation | `S_results.json`, `G6_REPORT.md`, `per_image/` |
| Provisional status | `status.json` |
| Write-once freeze | `freeze.json`/`.sha256` |
| Final verdict (only via `finalize` after T5(C/X)) | `final_status.json`, and `verdict.json` only if FINAL |

Everything is written only under `data/f3_runs/experiment/`. **Recorded with acceptance:**
* (a) the **T2c gate** is a P3 implementation requirement;
* (b) **`run_log.json` is excluded from the freeze and is not tamper-evident after the freeze**;
* (c) the **final verdict files currently have no separate integrity lock**; a verdict hash is **not** required for P2;
* (d) the **JSON model records are preserved alongside the pickled models**.

**P2-D10. Execution environment.**
* F3 executes in the laptop prepared environment **`envs/f3_t2_py313`** under **`k-sky_t1`** (OpenBLAS SkylakeX, 1 thread), **not on Colab**. This supersedes design §10 and v5 review decision 6.
* **Final confirmation in P3.**

**P2-D11. Locking.**
* P2 locks the **design, the amendment, the criteria and the configuration hash `9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296`**.
* The specification and package hashes may change in P3/P5/P6 **without** any change to a criterion.
* **P7 must identify the final specification and package hashes** and re-verify `config_sha256` = `9d24004f…`.

## 3. Pre-registered criteria (unchanged; quoted from `core.CRITERIA` and design §6)

**Operators are exactly as written** (decision review 2026-12-01: exact-fraction decisions, no tolerance; ≤ and ≥ pass at equality, < and > fail at equality).

| | Requirement |
|---|---|
| **G1** | mean over seeds Δ min-TPR (D-RF05 − B-RF05) at ROB05 on K_train ≥ **0.10**; photo-bootstrap CI lower > **0**; every seed Δ ≥ **0.05**; H1 rejected after Holm over H1–H4 at family-wise α **0.05** |
| **G2** | D-RF05 mean wFPR ≤ **0.10**; every seed ≤ **0.125**; mean max FPR increase over clean ≤ **0.08** |
| **G3** | clean ΔAUC (D − B) bootstrap CI lower ≥ **−0.02** |
| G4 | mean worst-condition AUC (D) ≥ **0.85** and ≥ comparator − **0.01** |
| G5 | mean K_unk wFPR (D) ≤ **0.12**; Δ K_unk min-TPR mean ≥ **0.10**, CI lower > 0, every seed ≥ **0.05** |
| G6 | each family h: mean FPR_h(D-LOFO-h) ≤ **0.15** and mean minTPR_h(D-LOFO-h) ≥ mean minTPR_h(B-LOFO-h); all four families; ties pass; descriptive flags NO DETECTION IN FAMILY (both arms) and SEED-INCONSISTENT |
| G7 | each generator g: mean clean AUC(D-LOGO-g) ≥ **0.85** and mean wFPR ≤ **0.15**; all three |
| G8 | H2 (CLIP) and H3 (DINOv2): Δ > 0 and Holm-rejected; both required |
| G9 | H4 (D-AVG − B-RF05): Δ > 0 and Holm-rejected |
| G10 | equal-count 10-bin ECE of the Platt-calibrated D-RF05 probability: pooled ≤ **0.05**, max over K_train conditions ≤ **0.10** (means over seeds) |

**Outcome rule (§6.5).**

| Condition | Category |
|---|---|
| any technical gate fails | NOT EVALUABLE |
| G1 fails | NOT SUPPORTED |
| G1 passes, G2 or G3 fails | PARTIAL: ROBUSTNESS AT A COST |
| G1 ∧ G2 ∧ G3 | DEGRADATION-AWARE TRAINING SUPPORTED |

* Qualifiers come from failed secondaries, plus SELECTION-SENSITIVE (pooled mean Δ < 0.05 or a different sign).
* The §6.6 fixed wording and the §7.3 shortcut statement always apply.
* The F2 gate stays 0.65 and the 0.8345 FAIL stands.

**Statistics.**
* Photo bootstrap B = 2000, `default_rng(0)`, ROB05 re-estimated in every replicate.
* p = (1 + #{Δ\* ≤ 0}) / (B + 1); Holm over H1–H4. The §6.6 "Holm p" wording uses the Holm-adjusted p.

**Technical gates.**

| Gate | Requirement |
|---|---|
| T0(a), T0(c), T0(d) | as in §6.1 |
| **T0(b)** | must PASS before execution (P6) |
| T1 | under A1 rev. 2 |
| T2 | PASS at decision level |
| **T2c** | P2-D7 (P3) |
| T3, T4 | as in §6.1 |
| T5(S) | as in §6.1 |
| T5(C/X) | required for FINAL |

* Gate status is NOT EVALUABLE / PROVISIONAL / FINAL.
* A pending gate is never treated as passed.

## 4. Pre-registered power statement (design §9.5, verbatim figures)

PRIMARY = G1 ∧ G2 ∧ G3, lower–upper Holm bracket; 500 replicates per cell; Wilson 95% intervals in §9.5.

| True effect | Exchangeable | Stressed |
|---|---|---|
| None (false pass) | 0.00–0.01 (Wilson upper ≤ 0.02) | 0.00 (upper ≤ 0.01) |
| Small (Δ min-TPR ≈ 0.10–0.13) | 0.25–0.37 | 0.10–0.17 |
| Moderate (Δ ≈ 0.20–0.27) | 0.80–0.83 | 0.48–0.57 |
| Large (Δ ≈ 0.29–0.38) | 0.86 | 0.70–0.73 |

**G3 under clean cost:**

| Clean cost | G3 pass rate |
|---|---|
| none | 0.83–0.96 |
| ΔAUC −0.007 | about 0.51 |
| ΔAUC −0.011 | about 0.25 |
| ΔAUC −0.028 | about 0.01 |

**Other figures:**
* the G2 increase clause binds only in the stressed regime (0.78–0.82);
* Holm costs up to about 0.1.

**Interpretation:**
* F3 is reliably sensitive only to a moderate-to-large gain under favourable conditions.
* **Joint G1–G3 only** (P2-D3).
* NOT SUPPORTED reads "not shown at this power" (C4).

## 5. Accepted limitations and qualifications (explicit)

1. **Synthetic power evidence.** The power evidence is synthetic, covers G1–G3 only, and carries the limitations in P2-D3. G4–G10, LOFO and LOGO have **no** pre-registered power.
2. **Development data only.** All F3 results are **exploratory development-data evidence** on the 119 S photos (development reuse disclosed, design §5.6). Crop seeds replicate cropping, not sampling.
3. **Seen degradations only (C1).** G1 measures robustness on the **tested** degradations. Generalisation evidence comes only from G5–G7, which can qualify but never block SUPPORTED.
4. **No new-photo FPR claim (C2).** G2 is measured on held-out S photos only.
5. **No shortcut or generator evidence (C3).** F3 cannot show shortcut elimination or generator evidence. The gate stays 0.65, measured 0.8345, FAIL.
6. **Comparator label (C5).** The comparator is reproduced **at decision level**; bit-for-bit identity is not established. The label "comparator B-RF05 reproduced at decision level; numerical exactness not established" accompanies every result. The 1e-9 bound of P2-D7 still applies.
7. **Integrity limits (P2-D9 b, c).** `run_log.json` is not frozen. Final verdict files have no separate lock.
8. **Non-gating integration evidence.** Integration Option A (attempt 2 PASS, `reports/AAWF_F3_INTEGRATION_A_ATTEMPT2_REPORT.md` `d8b5bb15…`; record `0788722e…`) is **synthetic-data software evidence only**. It is non-gating and is not F3 scientific evidence. P1 is complete and accepted, including the corrections.

## 6. Pending items and owners (not decided by P2)

| Item | Owner |
|---|---|
| Implement the T2c consistency gate (P2-D7); confirm the execution environment (P2-D10) | **P3** |
| Runtime, staging and stop rule (77,220 level-0 fits; level 1 dominates) | **P5** |
| T0(b) test-candidate mechanism (currently PENDING; blocks execution); dated note on design-text inconsistencies (§3 "D3 not used", §3 test-id refusal, §10 counts/runtime) | **P6** |
| Final execution approval `approvals/f3_experiment.json`, naming the final specification and package hashes and re-verifying `config_sha256` | **P7** |
| C/X stage and T5(C/X) (required for a FINAL verdict) | separate approval after the freeze |

## 7. Statements

* This record is the single dated P2 pre-registration record for AAWF-F3.
* **No execution is authorised.**
* No approval record was created.
* No model was fitted.
* No design, criterion, threshold, power figure, configuration, specification, code, package, result or historical record was changed in creating it.
