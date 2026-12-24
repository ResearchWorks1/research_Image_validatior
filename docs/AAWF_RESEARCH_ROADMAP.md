# AI-aware AAWF research roadmap (updated 2026-11-30: user decisions 1–5; S0 done; F3 v2 and S1 v2 designs for review)

## Current milestone (2026-11-30): S0 complete; F3 and S1 designs awaiting review and separate approvals

**User decisions (2026-11-30):**

| # | Decision | Status now |
|---|---|---|
| 1 | AAWF-F3 design direction **approved**; G1/G2/G3 retained; primary comparison fixed (clean-trained vs degradation-trained heads, same RF) | design v2 `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`. **Not implemented**; needs a separate implementation approval |
| 2 | Stage S0 **approved** (stored data, CPU) | **done**: `reports/SHORTCUT_S0_SMOOTHNESS_REPORT.md`; code `experiments/s0_smoothness/`; results `data/s0_smoothness/` |
| 3 | Stage S1 approved **in principle**, not for execution; optional generator-setting arm included (exploratory, separate) | protocol v2 `docs/SHORTCUT_S1_PROTOCOL.md`. **No images generated**; needs a separate execution approval |
| 4 | Gate stays **0.65**; 0.8345 remains FAIL; S1 indicative only | unchanged |
| 5 | Tier B planning-only; 28 test photos untouched; CP2 / Phase 3 / blockchain not approved | unchanged |
| — | Repository: duplicate `data/incoming/aawf_fusion_p1(1)/` | **done**: byte-identical to the reviewed folder (244/244); unstaged and excluded locally; not committed; report `reports/REPOSITORY_DUPLICATE_INTEGRITY_REPORT.md` |

**S0 key findings (indicative, 119 development pairs):**
* **Gap.** The smoothness gap is real: S-only gate statistics 0.843. It consists mostly of missing noise and fine detail. Strength by generator: SDXL > PixArt > SD3.5.
* **Entanglement.** The 17 low-level measurements are largely smoothness proxies (R² 0.91). Matching must use an extended nuisance family.
* **Detectors.** CLIP's clean separation survives matching (AUC 0.95–0.96 on the matched subsets); DINOv2's drops (0.81–0.85).
* **Residual separability.** Residual separability (MSCN structure, colour, about 0.89) may be genuine generator evidence and should not be matched away.
* **Matchable share at K = 8 (model-based):** SD3.5 87–96%, PixArt 41–72%, SDXL 31–63%.

**Update 2026-11-30 (later): design v3 delivered after the v2 review (design only, nothing executed).**
* **F3 v3:** `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`.
  * Selection harmonised: the F1 rule for both arms, so the comparator is the historical F2 RF@0.05; pooled-K_train sensitivity for both arms.
  * RF solver description corrected to `np_fix`.
  * G2 formalised; LOFO/LOGO leakage-free protocols; failure wording.
* **S1 v3:** `docs/SHORTCUT_S1_PROTOCOL.md`.
  * SDXL K 16; SD3.5 unchanged; X-SDXL and X-PixArt separate.
  * Same-model paired scoring with an optimism diagnostic.
  * Ledoit-Wolf Mahalanobis; selection probe; match rate.
* **Change log and approval table:** `docs/F3_S1_V3_CHANGE_LOG.md`. **Verification:** `reports/V3_DESIGN_VERIFICATION_REPORT.md` (28/28 PASS).

**Update 2026-11-30 (latest): v4 design review (design only; nothing executed).** Memo: `reports/F3_S1_V4_DESIGN_REVIEW.md`.
* **F3 v4:**
  * comparator corrected to F2 `RF@0.05|ROB05` (wFPR 0.056, min-TPR 0.375; the previously quoted 0.062/0.403 is `RF|ROB05`);
  * leakage map; T2 exact outputs + environment pin + fallback;
  * unsimulated clauses flagged; G1–G3 unchanged.
* **S1 v4:**
  * out-of-fold scoring with reconstructed F2 fold models;
  * caliper re-calibrated for balance (c = 0.75; the v3 value 1.94 was between-photo content variation);
  * predicted match rates very low;
  * the within-photo smoothness response is now the primary detector analysis;
  * selection probe with a permutation null.

**Update 2026-11-30 (v5 review; design only).** Memo: `reports/F3_S1_V5_DESIGN_REVIEW.md`.
* **F3 v5:** T2 threshold reconstruction specified (ROB10 numerical anchor; ROB05 re-executed; V1–V4).
* **Simulation v5:** false pass ≤ 2%; moderate-gain power 0.80–0.83 (exchangeable) / 0.48–0.57 (stressed).
* **S1 v5:** regression fully specified as an association study; probe NOT EVALUABLE rule.
* **Recommendation:** approve F3 implementation (package + dry run) next; **postpone S1 until after F3**.

**Update 2026-11-30: F3 implementation preparation delivered (no fitting).**
* **Package:** `experiments/aawf_f3/dist/aawf_f3_package.zip` (69963221…).
* **Checks:** tests 9/9 PASS; dry run ok, with 10,410 isolation checks and 0 failures.
* **Fitting:** blocked in code without approval records.
* **Report:** `results/reports/AAWF_F3_IMPLEMENTATION_DELIVERY.md`.
* **Next decision:** approve the T1/T2 reproduction (fitting) and its environment. S1 stays postponed.

**Update 2026-11-30: T2 environment prepared (checks only, no fitting).** Report: `reports/AAWF_F3_T2_ENVIRONMENT_REPORT.md`.
* **Environment:** isolated `envs/f3_t2_py313`: CPython 3.13.17 (3.13.18 has no Windows build), numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, hash-locked.
* **Bit-exact T2 not assured:** Windows vs Linux binaries; original CPU and thread count unrecorded; matrix-vector BLAS results here depend on thread count.
* **Recommended next step:** a one-fold "T1 environment probe" (fitting; needs approval).

**Pending decision points (user):**
* D1: approve or modify F3 secondary criteria G4–G10 and arms, then approve implementation (package + dry run), then the Colab run.
* D2: review S0 and the S1 protocol; choose SDXL K (8 or 16) and the SD3.5 alternative; then approve S1 execution.
* D3: whether to delete the byte-identical duplicate (not done).

**Remaining blockers to confirmatory evaluation:**
* no method meets its robustness criteria;
* gate FAIL (0.8345);
* no smoothness-matched or fresh data;
* thresholds transfer poorly to new photos.

**Unchanged:**
* CP2 NOT APPROVED; Phase 3 NOT APPROVED; gate 0.65; Tier B planning-only; blockchain deferred;
* adaptive weighting suspended (evidence preserved); R3-D10-a/b diagnostic only.

## Previous milestone (2026-11-29, later): consolidation complete; two designs awaiting the user's review
* **Frozen verdicts accepted by the user (2026-11-29, unchanged, not reinterpreted):**
  * R3-D8 closed NEGATIVE;
  * R3-D9 NOT SUPPORTED;
  * AAWF-F1 NOT SUPPORTED;
  * R3-D10-a TRACE NOT SUPPORTED;
  * **AAWF-F2 NOT FEASIBLE**;
  * **R3-D10-b v2 NOT SUPPORTED**.

| Priority | Item | Status | Document |
|---|---|---|---|
| 1 | Consolidated scientific write-up of the six experiments | **done** (v1) | `results/reports/PHASE2_CONSOLIDATED_RESEARCH_REPORT.md` |
| 1 | Supervisor summary | **updated** (v1 kept as `_v1`) | `reports/SUPERVISOR_PROGRESS_SUMMARY_2026-11-29.md` |
| 2 | **AAWF-F3** degradation-aware CLIP/DINOv2 head training (CPU, stored features) | **design v1 for review; not implemented** | `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`; synthetic criteria simulation `data/design_sims/aawf_f3_criteria_sim.*` |
| 3 | Smoothness-matched dataset pilot (S0 stored data only; S1 T4 generation) | **design-only proposal; no images generated** | `docs/SHORTCUT_SMOOTHNESS_MATCHED_PILOT_PROPOSAL.md` |
| 4 | Independent evaluation | **protected**: the 28 test candidates are untouched; Tier B planning only (`docs/TIER_B_INDEPENDENT_EVALUATION_PLAN.md`); CP2 not approved | — |

**Method status:**

| Status | Methods |
|---|---|
| Retained | DINOv2-F2 (condition-stable anchor); CLIP-F2 inside fusion; robust per-condition thresholds with the α 0.05 target / 0.10 evaluation margin |
| Suspended as a primary method | adaptive / condition-estimated weighting. The F1 and F2 implementations and evidence are preserved |
| Diagnostic only | R3-D10-b reconstruction distance; R3-D10-a low-level trace |
| Documented gaps | R3-D10-b design item E11 (TGIF part) NOT IMPLEMENTED / NOT EVALUATED; F2 C/X stored no per-image predictions (reproduced by frozen-inference replay) |

**Decision points (user):**
* D1: approve, modify or reject the AAWF-F3 design and its criteria.
* D2: approve, modify or reject shortcut-pilot Stage S0.
* D3: S1 generation in principle, and the optional generator-configuration arm.
* D4: confirm the gate's role (0.65, pilot results indicative only).
* D5: Tier B stays planning-only until a method passes its criteria.

**Unchanged:** CP2 NOT APPROVED; Phase 3 NOT APPROVED; F2 gate 0.65; no new images; blockchain deferred. Nothing is implemented or executed until the user approves.

## Previous milestone (2026-11-29): Phase 2 detector research results complete
| ID | Verdict (frozen, reproduced) | Report |
|---|---|---|
| R3-D8 | closed, negative (shortcut mitigation) | `results/reports/PHASE2_R3D8_VALIDATION.md` |
| R3-D9 | NOT SUPPORTED | `results/reports/PHASE2_R3D9_VALIDATION.md` |
| AAWF-F1 | NOT SUPPORTED | `results/reports/AAWF_F1_VALIDATION.md` |
| R3-D10-a | TRACE NOT SUPPORTED | `results/reports/PHASE2_R3D10A_VALIDATION.md` |
| **AAWF-F2** | **NOT FEASIBLE**: robust thresholds reduce wFPR 0.22 → 0.12; no P1 in all seeds; adaptive unsupported | `results/reports/AAWF_F2_VALIDATION.md` |
| **R3-D10-b v2** | **NOT SUPPORTED**: B1 pass; blur/downscale FPR 0.41–0.45; no complementarity | `results/reports/PHASE2_R3D10B_VALIDATION.md` |

## Previous milestone (2026-11-27, completed 2026-11-29): two Colab runs, started by the user
| ID | Status | Run | Package / config | Download after completion |
|---|---|---|---|---|
| **AAWF-F2** (primary) | laptop-verified; **APPROVED** for the full Colab CPU run | Colab CPU, about 1.5–3 h plus the TGIF download; guide `docs/AAWF_F2_GUIDE.md` | `027a427e…8703` / `ec927882…e164` | `phase2_store/aawf_fusion_p2` |
| **R3-D10-b v2** (supporting) | erratum E1 prepared and laptop-tested; real LPIPS and decoder checks must pass on Colab first | Colab T4, about 2–5 h; guide `docs/PHASE2_R3D10B_GUIDE.md` | see `reports/R3D10B_E1_DELIVERY.md` / `8e0b448a…c272` (v1 `cbdceb60…` preserved) | `phase2_store/r3d10b_aeroblade_v2` |

**Next steps:**
- The user runs the two notebooks and sends the folders.
- I import and verify them read-only, then write the validation reports.
- The CP2 inputs remain the F2 gate (unchanged at 0.65), the detector robustness results, the fusion evidence and, later, fresh Tier B data (generation not approved).


**Decisions 2026-11-26:**
* AAWF-F1 is the PRIMARY investigation; R3-D10-a is SUPPORTING. Both are approved in principle, and their v2 designs carry exact criteria awaiting approval.
* Noise σ 2–4 is approved for these exploratory experiments only.
* An AEROBLADE-style follow-up is described in `docs/PHASE2_R3D10B_AEROBLADE_NOTE.md` (not approved).
* The VAE cache is retained.
* The detector robustness requirement (FPR increase ≤ 10 pp; worst-condition AUC ≥ 0.75; absolute FPR reported) is approved ONLY as provisional exploratory criteria, not a CP2 gate change.

**Immediate milestone:** the first scientifically evaluated AI-aware adaptive fusion prototype (AAWF-F1).

**Main focus:** AI-Aware Attack-Adaptive Weighted Fusion for robust detection of authentic, fully AI-generated and partially AI-edited images.

**Deferred:** blockchain-anchored image provenance, until the AI-aware AAWF component is sufficiently developed and evaluated.

**Standing status:**
* CP2: NOT APPROVED. Phase 3: NOT APPROVED.
* The F2 gate stays at 0.65 (dataset gate, unchanged).
* The 28 test candidates are untouched. Reserved conditions (blur ≥ 1.0, WebP, social chains) are untouched. TGIF SDXL-fr and PS-sp are excluded.

## Completed evidence (preserved, read-only)
| Step | Result | Report |
|---|---|---|
| Run 3 pilot | F2 gate FAIL 0.8345 (smoothness); LaMa excluded | `results/reports/PHASE2_RUN3_PILOT_VALIDATION.md` |
| R3-D8 mitigation | negative: no treatment met the criteria | `results/reports/PHASE2_R3D8_VALIDATION.md` |
| R3-D9 aligned pairs | NOT SUPPORTED: frozen features miss the VAE trace. Positive findings: aligned training reduces the blur shortcut; DINOv2 is robust; JPEG history is not a confound; global models fail on spliced edits | `results/reports/PHASE2_R3D9_VALIDATION.md` |

## Stage A results (2026-11-26; completed)
| Pilot | Verdict | What it established |
|---|---|---|
| AAWF-F1 | NOT SUPPORTED | Fusion beats the best single detector (significant, small); no evidence that condition-adaptive weighting beats fixed weights (superiority not shown; equivalence not tested); degraded-authentic false positives (about 20–30% under blur) are unresolved; only DINOv2 is degradation-robust; the condition estimator leaks authenticity (0.83) |
| R3-D10-a | TRACE NOT SUPPORTED (degradation-sensitive, inconclusive control) | A strong, decoder-general native low-level VAE trace exists (0.85–0.87) but is JPEG- and blur-fragile; smoothness independence is not established |

## Design stage (2026-11-26; completed: both designs approved, frozen and implemented on 2026-11-27)
* **F1 and R3-D10-a:** accepted as completed exploratory investigations (both NOT SUPPORTED, frozen).
* **AAWF-F2 (primary):** `docs/AAWF_F2_ROBUST_FUSION_DESIGN.md`.
  * Robustness-constrained fusion with a factorial separation of objective (log-loss / Neyman–Pearson / DRO), weights (fixed / adaptive) and threshold (pooled / robust / cell).
  * Main comparison: robust adaptive vs robust fixed; robust-threshold-only baseline; DINOv2-anchored variant; class-independent estimator with a leakage gate; D3 as branch ablation.
  * Reuses F1's stored features; CPU about 1.5–2.5 h.
* **R3-D10-b (supporting, design only):** `docs/PHASE2_R3D10B_AEROBLADE_DESIGN.md`.
  * Cross-decoder (own AE excluded) reconstruction distance; equal-blur and circularity controls.
  * T4 about 45–90 min.
* **Independent evaluation plan** (F2 design §9):
  * Tier A: the 28 test candidates, used once (SD3.5 13, PixArt 11, SDXL 4);
  * **Tier B: ≥ 200 fresh photos with frozen-pipeline generation** (needs your approval);
  * Tier C: external sets;
  * reserved conditions only in the final test.

**Optional supporting step:** D10-b, AEROBLADE-style, with a σ-equalised smoothness control (separate approval; T4 about 15 min). A trainable CNN is not justified yet.

**Evaluation data:** the 28 validation photos have now been used three times. Any confirmatory claim needs fresh untouched data, such as the 28 test candidates once, under a pre-registered final test.

## Stage A (archived): both pilots implemented, frozen, laptop-tested and run on Colab (2026-11-26)
| ID | Design | Question | Compute | Decision it informs |
|---|---|---|---|---|
| **R3-D10-a** (supporting) | `docs/PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN.md` | Does a non-smoothness low-level VAE trace exist, survive JPEG and transfer? | Colab CPU about 1.5–2.5 h | whether D10-b (AEROBLADE-style) and/or D10-c (trainable CNN) is justified |
| **AAWF-F1** (PRIMARY) | `docs/AAWF_FUSION_PILOT_DESIGN.md` | Does condition-adaptive fusion of the existing detectors beat the best single detector and fixed fusion, and cut degraded-authentic false positives? | Colab CPU about 3–4.5 h | fusion architecture, reliability table, inconclusive policy |

They are independent: either can run, fail or be rejected without affecting the other. Inventory: `reports/R3D10_AAWF_F1_AVAILABILITY.md`.

## Stage B: after the Stage A results (each needs your approval)
| Option | Trigger | Compute |
|---|---|---|
| **D10-b:** AEROBLADE-style reconstruction distance (runs existing VAEs on existing images; transient reconstructions) | D10-a: trace weak, decoder-specific or JPEG-fragile | Colab T4 under 1 h, or CPU about 3 h; gated VAEs need the Colab HF_TOKEN |
| **D10-c:** trainable patch CNN on aligned pairs (NPR-style or ResNet-50, Rajan setup) | D10-a: trace exists, is not smoothness, and survives | Colab T4, a few hours; training scope, so an explicit decision is needed |
| **AAWF-F2:** fusion v2 that adds the low-level branch (if D10 is positive) and a reliability-gated inconclusive policy | F1: at least PARTIAL | CPU |
| **Detector-level robustness requirement (DLR)**, a complement to the dataset gate | provisional exploratory criteria now (F1 §4.8); formal adoption only by separate approval | protocol amendment only |

## Stage C: local AI-edit branch (partial-edit plan M1–M6)
* Follow `docs/PHASE2_PARTIAL_EDIT_PLAN.md`: a patch-level, full-resolution model with schema 0.3 output, including the `reliability` fields that AAWF uses.
* R3-D9 shows that this branch is **mandatory**: global detectors are at chance on spliced edits.
* It plugs into the fusion as the local head (F1 design §4.9).
* GPU; needs approval at the corresponding checkpoint.

## Stage D: fresh evaluation data and CP2 decision
* The 28 validation photos have been seen twice by then, so a **fresh, untouched evaluation set** is required:
  * the 28 test candidates, spent once, only for a final pre-registered test;
  * plus new untouched photos, if you approve generation.
* **CP2 decision inputs:** F2 gate status (dataset) + DLR results (detector) + aligned or low-level evidence + fusion evidence. You decide; nothing is automatic.

## Stage E: Phase 3 (large-scale training), then provenance
* **Phase 3:** only after CP2 approval.
* **Blockchain-anchored provenance:** integrated only after the AI-aware AAWF component is developed and evaluated. AAWF keeps three separate outputs:
  * AI involvement;
  * reference derivation;
  * ownership.

  Only verified outputs would be anchored.
