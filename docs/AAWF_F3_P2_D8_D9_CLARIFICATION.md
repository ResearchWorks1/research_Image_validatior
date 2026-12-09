# AAWF-F3 P2: clarification of P2-D8 (C1–C5) and P2-D9 (output plan), for final review (2026-12-01)

**Status: clarification only.** P2-D8 and P2-D9 are **not accepted**. No P2 record has been created, no approval made, nothing executed or changed. Both items are quoted from their sources:
* **C1–C5:** `reports/AAWF_F3_READINESS_REVIEW.md` §7 (sha `97971fb0…`).
* **Output plan:** the implemented code: `aawf_f3/f3run.py`, `export.py`, `freeze.py`, `verdict.py` in package `8742915f…`.

## 1. P2-D8: conditions on interpretation C1–C5

### 1.1 Exact wording (verbatim, readiness review §7, "Conditions on interpretation (to apply once ready)")

> * **C1.** Report G1 as robustness on the **tested** degradations of held-out S photos. Generalisation only per G5–G7.
> * **C2.** No statement on FPR control for new photos (M6). C/X results are exploratory second looks at previously seen data.
> * **C3.** No shortcut or generator-evidence statement (§7.3 wording). The gate stays 0.65 and 0.8345 FAIL.
> * **C4.** NOT SUPPORTED is read as "not shown at this power" (§9.5). No "no effect" wording.
> * **C5.** Every result carries the decision-level comparator label (A1 rev. 2), and no claim of Tier B, CP2, Phase 3 or deployment readiness.

### 1.2 How each condition is applied when reporting

**What the code already enforces vs what depends on the person writing the report.**
* *Automatically enforced:* the comparator label, the shortcut and gate statements, the §6.6 "not shown" templates, and NOT EVALUABLE/PROVISIONAL/FINAL labelling. These are in every result file.
* *Reporting rules:* C1, C2, the claim-scope part of C3, and the "no Tier B / CP2 / Phase 3 / deployment" part of C5 depend on how the F3 report is written. The P2 record would make them binding, and the F3 report must include a compliance check against each one (§1.3).

| Condition | Applied to | Required wording / practice | Forbidden | Enforced by code? |
|---|---|---|---|---|
| **C1** | G1 result (and the outcome category) | "Δ min-TPR at ROB05 on the 10 **tested** (K_train) degradation conditions, outer-held-out folds of the 119 development (S) photos". Any statement about **untested** parameters, combinations or types, or another generator, may cite **only** G5 (K_unk), G6 (LOFO) and G7 (LOGO), each with its own result, flags and qualifiers | presenting G1 as robustness to unseen or real-world degradations; generalising from G1 alone | no (reporting rule). G5–G7 values and qualifiers are produced automatically |
| **C2** | every FPR statement (G2, G5, G6, G7, per-condition FPR) | FPR is stated as measured on held-out S photos only (LOGO: on the held-out generator's S photos). C/X results, if ever produced after the freeze, are labelled "exploratory second look at previously seen data (validation 28 / FLUX 55); no criterion" | "FPR is controlled on new photos", "the threshold transfers", or any use of C/X as confirmation | partly: C/X cannot be opened before a verified freeze, and no C/X criterion exists in code. The wording is a reporting rule |
| **C3** | shortcut diagnostics SD1–SD5; any mention of smoothness or generators | only the §7.3 allowed phrases: "improved robustness to the tested degradations"; "measured smoothness reliance decreased / did not decrease (SD1–SD3, SD5)". SD4 restated as "F2 dataset gate unchanged: threshold 0.65, measured 0.8345, FAIL" | "shortcut eliminated", "generator evidence demonstrated", "gate passed"; using SD1–SD5 as a criterion | **yes for the statements:** `verdict.WORDING["SHORTCUT"]` and `GATE_STATEMENT` are attached to every status record and outcome; SD4 is a constant in code. Claim scope is a reporting rule |
| **C4** | a NOT SUPPORTED category; any failed secondary | "not shown at this power" with the pre-registered power (§9.5: moderate effect 0.80–0.83 exchangeable / 0.48–0.57 stressed; small 0.25–0.37 / 0.10–0.17; G1–G3 only). Failed G4/G8/G9 use the fixed §6.6 texts ("not shown …"). P2-D3 adds: the power applies to the joint G1–G3 pass only, not to G4–G10, LOFO or LOGO | "no effect", "equivalent", "harmful", "degradation-aware training does not work" | **partly:** the §6.6 templates and `WORDING["ALL"]` are filled automatically; the power sentence is a reporting rule |
| **C5** | every result file and report | each result carries the label **"comparator B-RF05 reproduced at decision level; numerical exactness not established"** (derived from `T2_RESULT.json`; refused if missing or wrong). States the outcome as exploratory development-data evidence | any claim of Tier B, CP2, Phase 3, deployment readiness or confirmatory evidence | **yes for the label:** required by `verdict.verdict()` and `status_record()`, written into `S_results.json`, `status.json`, `per_image/meta.json` and the freeze. The readiness claims are a reporting rule (the standard note "implies no Tier B, CP2, deployment or shortcut elimination" is attached automatically) |

### 1.3 Proposed compliance step (part of D8 if you accept it; no code change)

The eventual F3 report would contain a table, "Interpretation conditions C1–C5". For each condition it gives the sentence(s) in the report that apply it and a yes/no compliance check. The review of the F3 report would verify it.

## 2. P2-D9: the output plan (as implemented)

### 2.1 Location and access

* **Location.** Everything is written **only** under `data/f3_runs/experiment/`.
* **Creation.** It is created by `python -m aawf_f3.runner experiment` (`f3run.run`). That requires:
  * `approvals/f3_experiment.json` (P7) naming the spec, package and `k-sky_t1`;
  * T0(b) = PASS (P6).
* **Checker.** The integrity checker refuses this folder without a valid record.
* **Resumption.** A resumed run must match `f3_spec.json` exactly, and no run is possible once `freeze.json` exists.

### 2.2 Files, purpose and stage

| Stage | File(s) | Purpose | Written by |
|---|---|---|---|
| **A. Specification and verification** | `f3_spec.json`, `f3_spec.sha256` | the exact approved specification (re-hashed by every child, evaluation and freeze) | orchestrator |
| | `inputs_verification.json` | T0(a): S-scope input hashes vs review records; T2 result hash; package = working tree | `verify` child |
| | `run_log.json` | orchestrator sessions: approval, children, return codes, timings, stderr tails, stop-rule reason | orchestrator (appended) |
| **B. Raw experiment results (per job and seed)** | `jobs/<job>_s<seed>.json`, `jobs/propensity.json` | per child: status (DONE / INVALID / ERROR / NOT EVALUABLE), level-0 fit count vs expected, thread pools before/after, versions, sha256 of every file the job wrote, runtime | child |
| | `units/<variant>/s<seed>/flat.npz` | held-out per-row scores and decisions of every method (F2 flat layout) | child |
| | `units/<variant>/s<seed>/zout.npz` | raw outer out-of-fold level-0 scores per detector, condition and type | child |
| | `units/<variant>/s<seed>/recs.json` | per fold: recipes, weights, numerical ROB05/ROB10 thresholds, level-1 OOF scores and rows, single-head (R1/R2) records, D-AVG, G10 Platt parameters, threshold condition set, salts, training/test photo sets | child |
| | `units/<variant>/s<seed>/heads.json` | JSON coefficient dumps of every outer-fold head and the level-1 parameters (pickle-independent) | child |
| | `units/selection_<job>_s<seed>.json` | every recipe-selection table (8 candidates' inner AUCs, chosen recipe, margin) | child |
| | `models/final_<arm>_s<seed>.pkl` + `.json` | final models on all 119 photos for B, D, D_half, B_pool, D_pool (for a later C/X stage); JSON dump alongside | child |
| | `propensity/propensity.npz` | SD3 out-of-fold propensities and the clean measurements they use | propensity child |
| **C. Evaluation (scientific results, not yet a verdict)** | `S_results.json` | every number: per-seed tables with CIs, H1–H4 (raw and Holm-adjusted p), G1–G10 with exact decision fractions, LOFO/LOGO blocks, SD1–SD5, selection sensitivity, D_half; gates and gate detail; the comparator label; **`provisional_outcome`** (category + qualifiers) **only if all pre-freeze gates PASS** | `evaluate` stage |
| | `G6_REPORT.md` | the approved G6 reporting format (all four families, per seed, means, CIs, exact fractions, flags) | `evaluate` stage |
| | `per_image/test_<variant>_s<seed>.npz/.csv`, `per_image/level1_<variant>_s<seed>.npz`, `per_image/photos.npz/.csv`, `per_image/meta.json` | §8 reproducibility files: one row per held-out (photo, condition, class) with ids, generator, condition, seed, class, fold, raw and calibrated head scores, fused score / threshold / decision per method, calibrated probability; the level-1 rows behind every threshold; photos with measurements and propensities; metadata (label, spec, decimal thresholds, qualifiers, file hashes) | `evaluate` stage |
| **D. Decision status (provisional, never a verdict)** | `status.json` | the gate record (`verdict_status` NOT EVALUABLE or PROVISIONAL; every gate PASS / FAIL / PENDING; failed / pending gates; statement; label). The category appears **only** under `provisional_outcome` and only when PROVISIONAL. Includes the sha256 of `S_results.json` and the replay result (T5 for S) | `evaluate` stage |
| **E. Freeze (T4)** | `freeze.json`, `freeze.sha256` | write-once lock taken **before any C/X access**: spec, config, package, approval, design/A1/T2 hashes, label, `verdict_status`, `provisional_outcome`, gates at the freeze, sha256 of `S_results.json` and `status.json`, and the **sha256 of every file in the folder** (except `run_log.json`). Identical rewrite = no-op; different content refused | `freeze` stage |
| **F. Final verdict (after the separately approved C/X stage only)** | `final_status.json`; `verdict.json` **only if FINAL** | written by `finalize(T5(C/X))` after re-verifying the freeze: FINAL (all gates PASS; "F3 verdict: …") or NOT EVALUABLE (a gate failed). PENDING keeps the result PROVISIONAL and writes nothing | `finalize` (not called by any current stage) |

### 2.3 How the plan keeps results, provisional decisions, the verdict and the freeze apart

1. **Results vs decisions.**
   * Raw results (B) and the computed evaluation (C) contain numbers.
   * The decision status is a separate file (`status.json`), derived from tri-state gates.
   * A failed or pending pre-freeze gate removes the category and wording from `S_results.json` and leaves no category anywhere (tested).
2. **Provisional vs final.**
   * Before the C/X stage, the best possible status is PROVISIONAL. The category is stored only as `provisional_outcome`, with the statement "F3 provisional outcome (not a verdict): … — pending …".
   * `verdict.json` is written only by `finalize` and only for FINAL. No current stage calls `finalize`.
3. **Freeze vs everything after it.**
   * The freeze hashes every result and status file and is write-once.
   * `finalize` re-verifies the freeze before and after writing, and never modifies frozen files (tested).
   * C/X can be opened only after `require_freeze` passes.
4. **Auditability.**
   * Every job file is hashed in its job record. A resumed run re-verifies those hashes and stops on any change.
   * Fit counts are checked against the specification.
   * `replay.py` recomputes every reported number, including the exact decision fractions, from the per-image files alone with independent code; a mismatch fails T5(S).
   * T3 re-derives every threshold and decision from the stored records.
   * The integrity checker refuses the folder without a valid P7 record.

### 2.4 Points you should know before accepting D9 (disclosed; no change made)

| # | Point | Effect | Possible remedy (only if you want it) |
|---|---|---|---|
| a | **The P2-D7 consistency gate is not yet in the plan.** It will add a gate entry (e.g. `T2c`) to `status.json` and `freeze.json`, plus a comparison file | implemented in P3 (accepted D7); the file list gains one entry | none needed now; P3 will document it |
| b | `run_log.json` is **excluded from the freeze**, because the orchestrator appends to it after the freeze stage | the log is not tamper-evident after the freeze (it holds operational information only; every result file is frozen) | P3/P5 could write a separate post-freeze log hash, or end logging before the freeze |
| c | `final_status.json` / `verdict.json` are written **after** the freeze, so they are not covered by it | the final verdict file has no lock of its own; it references the verified freeze and is reproducible from the frozen `status.json` plus the T5(C/X) result | a `verdict.sha256` (or a second write-once lock) could be added when the C/X stage is designed |
| d | `models/*.pkl` are pickles (Python-version dependent) | the JSON dumps alongside are the pickle-independent record (§8) | none |

## 3. What acceptance would mean

* **Accepting P2-D8:** C1–C5 exactly as quoted in §1.1, applied as in §1.2, including the compliance table (§1.3).
* **Accepting P2-D9:** the output plan exactly as in §2.1–§2.3, with points 2.4 a–d acknowledged. Point a is to be delivered in P3; remedies b and c are optional and would need separate approval.
* **Neither changes** any criterion, threshold, configuration, specification or code.

I'm stopping here. The P2 record will be written only after your explicit acceptance of D8 and D9. P7 remains the separate execution authorisation.
