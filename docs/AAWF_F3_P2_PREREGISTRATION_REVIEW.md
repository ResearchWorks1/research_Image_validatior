# AAWF-F3 P2: pre-registration review package (2026-12-01)

**Status: REVIEW PACKAGE, NOT THE P2 RECORD.** Nothing here is signed or accepted by this document.
* **What happens next:** once you accept the decisions in §5, I will write **one dated P2 pre-registration record** that references this package.
* **What P2 does not do:** it authorises no execution and no scientific model fitting (F3, T1, T2 or any other). **P7 remains the separate final F3 execution authorisation.**
* **What was changed preparing this:** nothing. No design, power figure, threshold, configuration, criterion, specification, result or approval was changed. The sources were only read.

## 1. Identity of what is being pre-registered (exact hashes)

| Item | Path | sha256 | Status |
|---|---|---|---|
| F3 design v5 | `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md` | `d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba` | text unchanged since 2026-11-30. Its header still reads "DESIGN ONLY… not implemented" and §6 reads "draft for approval; not frozen"; P2 is the record that closes this (§6.1) |
| Amendment A1, revision 2 (T1 decision-level gate) | `docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1_v2.md` | `c007c99dab127681933bc309527d8ab7c66127a87ba6eb96b1f8def9bdd4ea74` | **approved 2026-11-30.** Approval recorded in `approvals/t2_reproduction.json` (`t1_gate: amendment_A1`, path + sha). The file's own header still says "PROPOSED… NOT APPROVED" because the document was preserved unedited (§6.1) |
| Amendment A1, revision 1 | `docs/AAWF_F3_DESIGN_V5_AMENDMENT_A1.md` | `eefd778f34fc671383bee94fcd9f2dd90217963262d27c4db5d657e8fdfd90c6` | preserved, **not accepted** |
| **F3 configuration / criteria hash** | `aawf_f3.core.config_sha256()` | **`9d24004f191c023883bc66fe51b31531557d7b0be036aba455c57d8a399ac296`** | unchanged since the P1 delivery. It covers the arms, condition sets, families, seeds, comparator and operating point, the pinned environment and **`CRITERIA`** |
| F3 experiment specification (current) | `aawf_f3.f3run.spec_sha256()` | `66dc2c8907fc00e27d71b6d47e64647e4f5408c3a32ee4898d5aabc9d671b837` | **will change** if P3/P5/P6 change spec fields (consistency gate, staging/stop rule, T0(b) mechanism). P7 must name the final value |
| F3 package (current) | `experiments/aawf_f3/dist/aawf_f3_package.zip` | `8742915f92079e73644319cb2c0ab21e51c62a85462cd6969ec6e92c83566ead` | working tree = package. Will change with any P3/P5/P6 code change |
| Decimal thresholds used for decisions | `aawf_f3.exact.THRESHOLDS` | (in the package) | equal to `CRITERIA` value by value (test `t_c_thresholds_unchanged`) |
| T2 result (comparator reproduction) | `data/f3_runs/t2/T2_RESULT.json` | `cbd5ca55105f3ddb09342d0e2b7e037beb9b81dc6652c59ac65618de8a5d6573` | final "PASS (reproduced at decision level; numerical exactness not established)" |
| T2 approval | `experiments/aawf_f3/approvals/t2_reproduction.json` | `abf50412d1dbfaa37e59432a4588f8a954409bb86220ba2ae0c08241aae3b1fe` | — |
| Power simulation (v5, authoritative) | `experiments/f3_design/simulate_f3_criteria_v5.py`; `data/design_sims/aawf_f3_criteria_sim_v5.json` / `.txt` | `8ee63eaa…6fe6878`; `e850c468…bea31e0`; `f4fb96b4…4cd0e` | synthetic design evidence |
| v5 design review (decisions list) | `reports/F3_S1_V5_DESIGN_REVIEW.md` | `c073aa4f35a2333aa9fb5de3c841f7b8cbab881435f86a100047ce6de13e916b` | — |
| v3 change log (approval table) | `docs/F3_S1_V3_CHANGE_LOG.md` | `adea9133971944e113c99af7764e9a81358b08cf2290bab162ca4d74ab249ba5` | — |
| Readiness review (P1–P7, C1–C5) | `reports/AAWF_F3_READINESS_REVIEW.md` | `97971fb06000286d1e91b170a78bc0b3bbaecdcd0c1dafec1892584540bdbd2d` | — |
| P1 completion / clarifications / decision review / corrections | `reports/AAWF_F3_P1_COMPLETION_REPORT.md`, `…_P1_CLARIFICATIONS.md`, `…_P1_DECISION_REVIEW.md`, `…_P1_CORRECTIONS_COMPLETION_REPORT.md` | `478b5316…`, `70e399d1…`, `808ad3a7…`, `e629682b…` | — |
| Integration A attempt 2 | `reports/AAWF_F3_INTEGRATION_A_ATTEMPT2_REPORT.md`; `approvals/f3_integration_check_attempt2.json` | `d8b5bb15…`; `0788722e…` | PASS (synthetic) |

## 2. The pre-registered content (as it stands; nothing new)

**Hypotheses (design §2).**
* **H-F3:** D-RF05 beats B-RF05 on min-condition TPR at controlled worst-condition FPR, without clean loss.
* **H-F3a / H-F3b:** per head.
* **H-F3c:** D-AVG beats B-RF05.

**Primary contrast (§4.1).**
* **B-RF05:** clean-trained heads; the stored F2 configuration `RF@0.05|ROB05`.
* **D-RF05:** heads trained on clean + 9 K_train degradations.
* **Identical across both arms:** selection (F1 clean-AUC rule), search space, Platt, `np_fix` at α 0.05, ROB05 operating point, folds, seeds and photos. **Only the training rows differ.**
* **Secondary and diagnostic arms:** D_half; B_pool / D_pool (pooled-K_train selection sensitivity); D-AVG; LOFO × 4 families; LOGO × 3 generators (§4.2, §5.5).

**Criteria** (`CRITERIA`, unchanged; operators exactly as written):

| | Requirement |
|---|---|
| **G1** | mean over seeds Δ min-TPR (D − B) ≥ **0.10**; bootstrap CI lower > **0**; every seed Δ ≥ **0.05**; H1 rejected after Holm over H1–H4, family-wise α **0.05** |
| **G2** | mean wFPR ≤ **0.10**; every seed wFPR ≤ **0.125**; mean max FPR increase over clean ≤ **0.08** |
| **G3** | clean ΔAUC (D − B) bootstrap CI lower ≥ **−0.02** |
| G4 | mean worst-condition AUC (D) ≥ **0.85** and ≥ comparator − **0.01** |
| G5 | mean K_unk wFPR (D) ≤ **0.12**; Δ K_unk min-TPR mean ≥ **0.10**, CI lower > 0, every seed ≥ **0.05** |
| G6 | each family: mean FPR_h(D-LOFO) ≤ **0.15** and mean minTPR_h(D-LOFO) ≥ mean minTPR_h(B-LOFO); all four required |
| G7 | each generator: mean clean AUC(D-LOGO) ≥ **0.85** and mean wFPR ≤ **0.15**; all three required |
| G8 | H2 (CLIP) and H3 (DINOv2): Δ > 0 and Holm-rejected; both required |
| G9 | H4 (D-AVG vs B-RF05): Δ > 0 and Holm-rejected |
| G10 | ECE (equal-count, 10 bins) of the Platt-calibrated D-RF05 probability: pooled ≤ **0.05**, max over conditions ≤ **0.10** (means over seeds) |

**Verdict rule (§6.5).**

| Condition | Category |
|---|---|
| any T-gate fails | NOT EVALUABLE |
| G1 fails | NOT SUPPORTED |
| G1 passes, but G2 or G3 fails | PARTIAL: ROBUSTNESS AT A COST |
| G1, G2 and G3 pass | DEGRADATION-AWARE TRAINING SUPPORTED |

* Qualifiers come from failed secondaries, plus SELECTION-SENSITIVE (pooled Δ < 0.05 or a sign change).
* Fixed wording (§6.6) and the shortcut statement (§7.3) apply.
* The gate stays 0.65, and the 0.8345 FAIL stands.

**Statistics.**
* Photo bootstrap B = 2000, `default_rng(0)`, one shared photo-weight vector per replicate across arms and seeds.
* ROB05 is re-estimated in every replicate.
* One-sided p = (1 + #{Δ\* ≤ 0}) / (B + 1); Holm over H1–H4.

**Technical gates.**
* T0–T5 as in §6.1, with T1 under A1 rev. 2.
* T2 is PASS at decision level, which carries the required label.

## 3. Statistical power (design §9.5, quoted unchanged)

**Status.**
* **Synthetic design evidence only.** No project data was used. The figures describe how the **criteria** behave under **assumed** score models; they do not predict the F3 outcome.
* The tool, its output and the 856 s runtime are as in §9.5.

**Assumptions:**
* Gaussian scores; a photo random effect ρ 0.8 shared across conditions and seeds;
* authentic mean shift under smoothing/resizing; AI loss under noise;
* paired arms with photo-effect correlation κ 0.8; 119 photos, 5 grouped folds, 3 crop seeds;
* calibrated to `RF@0.05|ROB05`: targets wFPR 0.056, min-TPR 0.375, AUC 0.940, increase 0.045; achieved 0.051, 0.363, **0.957**, 0.038;
* **stressed** regime: fold clustering g = 1.1, wFPR 0.068, min-TPR 0.336, a pessimistic bracket;
* treatment: shifts × (1 − r), r ∈ {0, 0.25, 0.5, 0.75}; clean change dd ∈ {0, −0.15, −0.25, −0.5};
* frozen ROB05 rule;
* G1 with thresholds re-estimated in the bootstrap (B = 400 in the simulation);
* **Holm bracketed:** lower bound p₁ ≤ 0.0125, upper bound p₁ ≤ 0.05, because H2–H4 were not modelled;
* G2 including the increase clause; G3;
* 500 replicates per cell; Wilson 95% intervals.

**Headline figures** (PRIMARY = G1 ∧ G2 ∧ G3; lower–upper Holm bracket):

| True effect | Exchangeable | Stressed |
|---|---|---|
| **None (false pass)** | 0.00–0.01 (Wilson upper ≤ 0.02) | 0.00 (upper ≤ 0.01) |
| Small (Δ min-TPR ≈ 0.10–0.13) | **0.25–0.37** | **0.10–0.17** |
| **Moderate (Δ ≈ 0.20–0.27)** | **0.80–0.83** | **0.48–0.57** |
| Large (Δ ≈ 0.29–0.38) | 0.86 | 0.70–0.73 |

**Clean-cost behaviour (G3):**

| Clean cost | G3 pass rate |
|---|---|
| none | 0.83–0.96 |
| ΔAUC −0.007 | about 0.51 |
| ΔAUC −0.011 | about 0.25 |
| ΔAUC −0.028 | about 0.01 |

**Other figures:**
* the G2 increase clause binds in the stressed regime only (pass 0.78–0.82);
* Holm costs up to about 0.1 of power.

**Limitations (§9.4, §9.5):**
* a Gaussian linear-shift model;
* imperfect calibration (AUC 0.957 vs 0.940);
* the stressed regime brackets rather than reproduces the real data;
* effect sizes are assumptions;
* H2–H4 are not modelled (Holm only bracketed);
* **LOFO, LOGO, calibration and the other secondaries were not simulated**;
* crop seeds may be more dependent than modelled.

**Interpretation required by the design.**
* F3 is reliably sensitive only to a moderate-to-large gain under favourable conditions.
* A **NOT SUPPORTED result means "not shown at this power", never "no effect"** (condition C4).

**Design recommendation (§9.5 item 6):** option (a), accept the stated power and keep G1–G3 unchanged. Not yet formally accepted; see §5, P2-D3.

## 4. Status of everything (accepted / pending / non-gating)

### 4.1 Accepted (by your recorded decisions)

| Item | When / where |
|---|---|
| Design direction; G1–G3 retained; primary contrast fixed; nested photo-grouped validation, matched degradations, training-only fitting, per-seed reporting | design §12 (2026-11-30) |
| G1–G3 unchanged; G4–G10 kept as proposed secondaries with clarified definitions; corrections A1–A9 (v2 review) | design §12 |
| T2 specification (ROB10 anchor, ROB05 reconstruction, V1–V4, pinned environment, 1e-9 decision-level fallback) and its execution; **T2 PASS at decision level** | T2 approval + result (2026-11-30) |
| **Amendment A1 rev. 2** (T1 decision-level gate and label) | approved 2026-11-30; `t2_reproduction.json` |
| P1 implementation incl. D1–D9 (SD3 17-measure propensity; LOGO salts; B-LOGO; final models; G10 Platt in-process; G8 = R1/R2; T0(b) to P6; D8 NOT EVALUABLE on missing conditions; D9 non-gating comparison) | 2026-11-30; **P1 accepted 2026-12-01** |
| P1 corrections: exact-fraction decision policy (no tolerance); deterministic CI/p; Holm-adjusted p in the wording; G6 mean-over-seeds rule and ≥ tie behaviour retained; G6 flags NO DETECTION / SEED-INCONSISTENT; NOT EVALUABLE / PROVISIONAL / FINAL gate status; **T0(b) must PASS before execution** | decision review approved 2026-12-01 |
| Option A integration: Step 1, safety corrections, fix; **attempt 2 PASS** (synthetic) | 2026-12-01 |
| Unchanged and not open: gate 0.65 / 0.8345 FAIL; frozen verdicts (F2 NOT FEASIBLE, R3-D10-b v2 NOT SUPPORTED, …); no Tier B, CP2, Phase 3 or blockchain; 28 test photos protected; duplicate folder kept | standing instructions |

### 4.2 Applied in approved work, but never formally accepted as pre-registered (need explicit P2 acceptance)

| Item | Where applied | Source of the open question |
|---|---|---|
| Comparator `RF@0.05\|ROB05` (not `RF\|ROB05`) | T2 targets, P1 | v5 review decision 1; v4 R1 ("needs approval") |
| **Power statement accepted as stated (option a)** | — | v5 review decision 3; design §9.5 item 6; readiness P2 |
| Secondary criteria G4–G10, qualifiers, §6.6 wording, LOFO/LOGO protocols | implemented in P1 | v5 review decision 4; v3 log items 2–3 |
| Selection rule: F1 clean-AUC rule for both primary arms + pooled-K_train sensitivity for both | implemented in P1 | v3 log item 1 |
| C and X used only as exploratory post-freeze looks (no criterion) | implemented (closed before the freeze; C/X stage not built) | v3 log item 4; design §6.4 |
| Interpretations made in code: G8/G9 = "mean Δ > 0 **and** Holm-rejected"; AUC pooled over outer folds on the fused scale; one bootstrap weight vector shared across seeds; SD1–SD5 descriptive point estimates per seed | P1 (P1 completion §7.4; clarifications §2–§4) | your approval of the corrections preserved them but did not accept them as interpretations |
| Interpretation conditions C1–C5 (claim scope) | — | readiness review §7 |
| Output plan: `data/f3_runs/experiment/`; unit files; per-image CSV/NPZ; `replay.py`; `S_results.json`, `status.json`, `G6_REPORT.md`; write-once freeze; final verdict only via `finalize()` after T5(C/X) | implemented in P1 / corrections | readiness P2 ("the output plan") |
| Whether §9.5 satisfies the design's "re-run the simulation on the final frozen criteria text before the freeze" (§9.0, §9.3 item 6) | — | G1–G3 text unchanged since v5; secondaries never simulated |

### 4.3 Pending, owned by later prerequisites (P2 records them; it does not decide them)

| Item | Owner | Note |
|---|---|---|
| **Formal role of the T2 comparator consistency check** (F3 arm B vs `data/f3_runs/t2/`) | **P2 decides the rule** (§5, P2-D7); P3 implements | currently non-gating (D9) |
| Execution environment: laptop `envs/f3_t2_py313`, `k-sky_t1`, not Colab (supersedes design §10 Colab and v5 review decision 6) | P3 | recommended to be stated in P2 (P2-D10) |
| Runtime, staging and stop rule (77,220 level-0 fits; Integration A timing: level 1 dominates, about 4–5 h estimated) | P5 | spec fields will change |
| T0(b) test-candidate mechanism (currently PENDING; blocks execution); design-text inconsistencies (§3 "D3 not used", §3 test-id refusal, §10 counts and runtime) | P6 | dated note; v5 text unchanged |
| Final execution approval (`approvals/f3_experiment.json` naming the final spec and package) | **P7** | — |
| T5(C/X) post-freeze stage (needed for a FINAL verdict; otherwise PROVISIONAL) | separate approval after the freeze | — |

### 4.4 Non-gating information (context only; never evidence for F3 claims)

* **Integration A attempt 2:** synthetic-data software evidence (§7).
* **T1 probe:** tier B in all 6 configurations (environment choice).
* **Seed-2 sensitivity review:** D3 head 8.73e-10, no decision effect.
* **S0 smoothness diagnostics.**
* **Fit-count CSV and timing measurements.**
* **The non-gating B-vs-T2 comparison output**, unless P2-D7 makes it a gate.

## 5. Decisions requiring your explicit acceptance (recommendations; nothing changes otherwise)

| # | Decision | Options | My recommendation |
|---|---|---|---|
| **P2-D1** | Pre-register **design v5** (`d37a044b…`) with **A1 rev. 2** (`c007c99d…`) as the F3 protocol, with the status lines inside both files recorded as historical (not edited) | accept / modify | **accept** |
| **P2-D2** | Comparator **`RF@0.05\|ROB05`** at ROB05, with `RF\|ROB05` and `RF\|ROB10` as reference rows only | accept / choose another | **accept** (it is what T2 reproduced) |
| **P2-D3** | **Power statement (§9.5) accepted as stated, G1–G3 unchanged** (option a). §9.5 is the authoritative pre-freeze simulation for G1–G3. Secondaries remain unsimulated (stated limitation). NOT SUPPORTED means "not shown at this power" | (a) accept; (b) relax G2 clauses (weakens FPR control); (c) more data (impossible now) | **(a)** |
| **P2-D4** | **Secondary criteria G4–G10, qualifiers, §6.6 wording, LOFO/LOGO protocols, selection rule (F1 rule both arms + pooled sensitivity), D_half** as implemented | accept / modify | **accept** |
| **P2-D5** | Interpretations: G8/G9 "Δ > 0 and Holm-rejected"; AUC pooled over folds; shared bootstrap weights across seeds; SD1–SD5 descriptive point estimates. The G6 rules and exact policy are already accepted | accept / modify | **accept** (all follow the design text; none relaxes a criterion) |
| **P2-D6** | C/X: exploratory post-freeze only, no criterion. A verdict is FINAL only after T5(C/X) passes; otherwise PROVISIONAL | accept / modify | **accept** |
| **P2-D7** | **T2 comparator consistency check**: arm B inside F3 vs the T2 outputs (identical code, environment and data). (i) **Gating:** T-gate "T2c" requires B recipes identical to T2 (75/75 per seed), decisions identical for `RF@0.05\|ROB05`, `RF\|ROB05`, `RF\|ROB10`, and max \|Δ score\| ≤ 1e-9 (the A1/T2 tolerance, not a new number). Failure → NOT EVALUABLE. Implemented in P3 (spec change). (ii) **Non-gating:** reported only, with a pre-registered caveat sentence if inconsistent. (iii) Gating at exact equality only | (i) / (ii) / (iii) | **(i)**: it ties the F3 comparator to the reproduced state using the already-registered tolerance. (iii) would make an otherwise valid run NOT EVALUABLE for last-bit noise |
| **P2-D8** | Adopt interpretation conditions **C1–C5** (readiness §7) as pre-registered reporting constraints | accept / modify | **accept** |
| **P2-D9** | Output plan as implemented (§4.2 row) | accept / modify | **accept** |
| **P2-D10** | State in P2 that F3 executes in the laptop prepared environment `envs/f3_t2_py313` under `k-sky_t1` (not Colab). Final confirmation in P3 | accept / defer entirely to P3 | **accept in principle; confirm in P3** |
| **P2-D11** | P2 locks the **design, amendment, criteria and configuration hash (`9d24004f…`)** and all rules above. It records that the spec and package hashes will change in P3/P5/P6 **without** changing any criterion, and that P7 must name the final spec and package and re-verify `config_sha256` = `9d24004f…` | accept / modify | **accept** |

## 6. Notes the P2 record must state explicitly

1. **In-file status lines are historical.**
   * Design v5's header ("DESIGN ONLY…", §6 "draft for approval; not frozen") and A1 rev. 2's header ("PROPOSED… NOT APPROVED") are preserved unedited.
   * Their current status is established by the dated records (§4.1) and by P2.
2. **No P2 effect on execution.** P2 creates no approval record, enables no fitting, and does not change `f3run`. F3 also remains blocked in code by the missing `f3_experiment.json` and by T0(b) = PENDING.
3. **No new numbers.** Every threshold, tolerance and power figure in P2 is quoted from the design, A1 rev. 2, the T2 specification or `CRITERIA`.

## 7. Synthetic integration evidence vs F3 scientific evidence

| | Integration A attempt 2 | F3 experiment (not run) |
|---|---|---|
| Data | in-memory synthetic arrays (seed 20261201, `synth:` ids) | stored S features of the 119 development photos |
| Code | real F3 job code, fold 0 only (plus B_repeat) | full nested run, all arms, 5 folds, 3 seeds |
| Computes G1–G10, outcome or verdict | **no** (evaluate/verdict/freeze never called) | yes |
| What it shows | the real level-1 paths (incl. missing family/cell, small LOGO set, sample weights, final models, propensity) run without error in the prepared environment under `k-sky_t1`; counts exact; determinism; safety controls work | whether degradation-aware training improves robustness (within C1–C5) |
| What it cannot show | anything about detection performance or the hypotheses | shortcut elimination, generator evidence, FPR control on new photos |
| Status | software evidence, **non-gating** | requires P2 + P3 + P5 + P6 + P7 |

**P1 status.** Complete and accepted (2026-12-01), including the corrections: 48 → 59 fit-free tests, integrity checks, package `8742915f…`.

**Option A status.** Attempt 1 was INTEGRATION FAIL (environment-check defect, 0 fits; preserved). **Attempt 2 was INTEGRATION PASS** (`reports/AAWF_F3_INTEGRATION_A_ATTEMPT2_REPORT.md`, `d8b5bb15…`).

## 8. Draft outline of the final P2 record (unsigned; written only after acceptance)

`docs/AAWF_F3_P2_PREREGISTRATION_RECORD.md`, dated, containing:
1. identity table (§1 hashes);
2. accepted decisions P2-D1 … D11, with your wording of acceptance;
3. the criteria table and verdict rule (verbatim from §2);
4. the power statement and its interpretation (verbatim from §3);
5. accepted interpretations and the exact decision policy;
6. the gate rules, including the chosen P2-D7 option;
7. conditions C1–C5;
8. the output plan;
9. pending items with owners (P3, P5, P6, T5(C/X), P7);
10. explicit statements that no execution is authorised;
11. the sha256 of the record itself, computed after writing.

No code, specification or package change is part of P2. The P2-D7 option (i), if chosen, is implemented in P3.

I'm stopping here. Nothing is final until you accept, modify or reject P2-D1 … P2-D11.
