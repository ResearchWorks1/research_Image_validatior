# AI-image detection: architecture decision record (ADR)

| | |
|---|---|
| **Status** | **CONDITIONALLY ACCEPTED IN PRINCIPLE** (your review of 2026-12-01; see §10). **Formal approval is still pending.** This is not approval to implement, download, train, fit or run anything |
| **Date** | 2026-12-01 |
| **Supersedes** | nothing. It refines `reports/AAWF_ARCHITECTURE_REVIEW_2026-12-01.md` |
| **Scope** | architecture and evaluation design only |

**Not done:**
* no source code, configuration, dataset or experiment record was changed;
* nothing was trained, fitted or run;
* no restricted data was accessed. The checks in §7 read only directory names, file counts, code constants and aggregate fields of existing reports.

**Preserved unchanged:**
* the F1, F2 and F3 records, preregistrations, thresholds, gates and approvals;
* the governance restrictions (CP2, Phase 3, gate 0.65, reserved data, B7/T0(b), P7).

---

## 1. Context

The main objective is image-level AI-involvement detection: **authentic / fully AI-generated / partially AI-modified / uncertain**. Ownership verification, reference matching and blockchain anchoring are deferred.

The review found these gaps:
* two unconnected code lines;
* no trained local (partial-edit) branch;
* no calibrated abstention;
* four open architecture questions. ADR-1 to ADR-4 answer them using your provisional directions.

## 2. Decisions

### ADR-0: objective and terminology (records your direction)

* **Decision.**
  * The detector is the primary research product.
  * "AAWF fusion" means the fusion of global evidence inside the detector.
  * "Adaptive" weighting is a hypothesis, **not supported** by F1 or F2. The current fusion is robust fixed fusion (F2 RF).
  * Ownership, reference matching and provenance are deferred consumers of the detector's output.
* **Consequence.** Documentation that describes the detector as "Stage 0 before AAWF ownership verification" is to be re-worded in a later, separately approved documentation step. It is not changed now.

### ADR-1: ELA stays local forensic evidence

* **Decision.**
  * ELA, and the other forensic patch features (noise residual, high-frequency ratio, blockiness), are inputs to the **local branch** only.
  * They are **not** added to global AAWF fusion.
* **Rationale.**
  * ELA's value is localising recompression inconsistencies.
  * As global evidence, low-level cues proved JPEG- and blur-fragile (R3-D10-a) and smoothness-entangled (S0: R² 0.91).
  * There is no experiment supporting a global role.
* **Reversal condition.** A separately approved, pre-registered experiment shows that adding ELA to global fusion improves the registered robustness criteria without increasing shortcut reliance.
* **Code impact (later).** None for the research line, where fusion never used ELA. The line-A CIFAKE classifier, which concatenates forensic and deep features, keeps baseline status only.

### ADR-2: separate non-AI-manipulation indicator

* **Decision.** The output has **two independent axes**:
  * **AI-involvement axis**, one of four outcomes: *no AI involvement detected* / *fully AI-generated* / *partially AI-modified* / *uncertain*.
  * **Manipulation indicator** (any editing, AI or not), one of: *no manipulation detected* / *non-AI manipulation indicated* / *uncertain*. It includes a localisation map when indicated.
  * **"Authentic" as an overall statement** requires *no AI involvement detected* **and** *no manipulation detected*. A non-AI-edited photo is never reported as "authentic"; it is reported as "no AI involvement detected, non-AI manipulation indicated".
* **Rationale.**
  * `ai_detection_module/labels.py` already separates the classes: AUTHENTIC, NON_AI_EDIT, AI_GENERATED, AI_REGENERATED; image class `non_ai_manipulated`.
  * Non-AI manipulation is not evidence of AI. Conflating the two would make the AI-axis false-positive rate meaningless.
  * Non-AI edits are the essential hard negatives for the partial-AI class.
* **Source of the evidence.** The local branch's patch classifier, with classes authentic / non-AI edit / AI edit. No global component is needed.
* **Existing taxonomy decisions (`labels.py`, partial-edit plan v3), recorded and unchanged:**
  * full-regeneration inpainting (sd2-fr, SDXL-fr) is **partially AI-modified**; outside-mask pixels are AI_REGENERATED;
  * learned non-diffusion inpainting (LaMa) counts as **AI**, reserved as a separate external test.

### ADR-3: reference-aware mode is deferred

* **Decision.**
  * Original-versus-suspect comparison (`ai_detection_module/alignment.py`, change maps in `data/tgif_derived/change/`) is **outside** the main detector.
  * It is documented as deferred future functionality, together with ownership verification.
  * The detector is evaluated **blind**: it uses no reference image.
* **Consequence.**
  * Reference-derived inputs are not used to train or evaluate the detector.
  * The existing code is kept, unused by the detector path. No code change now.

### ADR-4: operating points are selected by a procedure, not invented

* **Decision.**
  * No threshold, false-positive limit or coverage target is fixed in this ADR.
  * §6 defines how they will be chosen: your policy targets → a pre-registered selection rule on validation data → a single held-out confirmation.
  * Every number must come from a pre-registered rule or from your explicit decision.

### ADR-5: "uncertain" is an abstention (follows from ADR-2 and ADR-4)

* **Decision.**
  * *Uncertain* is a decision outcome, not a ground-truth class.
  * It is evaluated by selective-prediction metrics: coverage, and risk on decided images.
  * It is triggered by low confidence, conflicting branch evidence, or a pre-registered reliability flag.

## 3. Proposed architecture and data flow (document only)

```
 INPUT IMAGE (blind: no reference)
   │
   ▼
 PREPROCESSING  decode → views (Vg / Vn) → native-resolution copy for patches
   │
   ├────────────────────────────────────────┐
   ▼                                         ▼
 RELIABILITY PROBES (no classification)      [deferred: reference-aware mode,
   17 quality measurements, size / format       ownership, provenance (ADR-3)]
   → "out-of-tested-range" flags only
   │ (to the decision layer; NOT a classifier input: smoothness / leakage risk)
   │
   ├──► GLOBAL BRANCH ("is the WHOLE image synthetic?")
   │      CLIP ViT-B/32 → head D1      DINOv2-small → head D2
   │      (D3 aligned head, low-level traces: diagnostic only)
   │      AAWF fusion: Platt-calibrated logits → robust FIXED fusion (F2 RF@0.05);
   │      head training regime (clean vs degradation-aware) chosen from the F3 outcome
   │      OUTPUT  s_g = P(fully AI) · calibrated · per-condition reliability
   │
   ├──► LOCAL BRANCH ("WHERE is the image edited, and how?")    [Stage C, not yet built]
   │      native-resolution patch grid
   │      forensic patch features: ELA energy, noise residual, HF ratio, blockiness (ADR-1)
   │      [+ DINOv2 patch embeddings, plan M4]
   │      patch classifier → per-patch posteriors {authentic, non-AI edit, AI edit}
   │      OUTPUT  AI-edit map + area a_AI + region score s_AI
   │              non-AI-edit map + area a_N + region score s_N
   │              map uniformity u
   │
   ▼
 DECISION LAYER (§4)  calibrated thresholds and abstention from §6
   │
   ▼
 OUTPUT RECORD (schema 0.3 proposal)
   ai_involvement:   none_detected | fully_ai_generated | partially_ai_modified | uncertain
   manipulation:     none_detected | non_ai_manipulation_indicated | uncertain     (ADR-2)
   overall_authentic: true only if ai_involvement = none_detected AND manipulation = none_detected
   scores: s_g, s_AI, a_AI, s_N, a_N, u ; maps ; reliability flags ; abstention reason
   (deferred consumers: ownership verification, provenance anchoring)
```

**Data-flow rules:**
1. Each branch is trained and calibrated separately, on its own data, with grouped (source-photo) splits.
2. Reliability probes may only *withhold* a decision (abstain). They never push it towards a class.
3. Only the decision layer emits outcomes.
4. No reference image enters the detector.

## 4. How global and local evidence will be combined (eventual design)

**Inputs to the decision layer:** s_g; local summaries (s_AI, a_AI, s_N, a_N, u); reliability flags. All are out-of-fold or held-out, never in-sample.

**Stage 1: a transparent rule table, pre-registered.** Thresholds τ come from §6, never hand-set.

| Evidence pattern | AI-involvement outcome |
|---|---|
| s_g ≥ τ_g and the AI-edit map covers most of the image (a_AI ≥ τ_cover, u high) | fully AI-generated |
| s_g < τ_g and a localised AI region (s_AI ≥ τ_AI, τ_min ≤ a_AI < τ_cover) | partially AI-modified |
| s_g < τ_g′ and s_AI < τ_AI′ (both clearly low) | no AI involvement detected |
| anything else (high s_g but a localised map, scores in the bands between τ and τ′, reliability flag set) | uncertain |

The manipulation axis comes from (s_N, a_N) in the same way, independently of the AI axis.

**Stage 2 (only if justified): a learned combiner.** A small stacked classifier on out-of-fold branch outputs. It is adopted only if a pre-registered comparison shows it beats Stage 1 on the §5 metrics without losing coverage or calibration.

**Known interactions to handle explicitly:**
* **Full-regeneration edits** (sd2-fr) alter all pixels. Both s_g and the local map may react, so the fully-vs-partial boundary must be tuned on such cases, not only on spliced edits.
* **Fully AI images** should produce uniform local maps. This is a consistency check, not an assumption, and must be verified.

## 5. Evaluation datasets and metrics per output

**Data status key:** *dev* = usable for development now; *later* = needs a separate approval or a gate; *reserved* = one-time confirmatory use only.

| Output | Datasets (status, §7) | Primary metrics | Secondary |
|---|---|---|---|
| **Fully AI-generated vs no AI** | F2 S, 119 photos (*dev*; also F3's input); FLUX X and validation C (*later*: after the F3 freeze); Tier A, 28 test candidates (*reserved*); Tier B (*later*, planning) | TPR at fixed authentic FPR; worst-condition FPR over the registered degradations; AUC | per-generator / unseen-generator TPR; calibration (ECE per condition) |
| **Partially AI-modified vs no AI** | TGIF training sd2-sp / sd2-fr + authentic originals (*dev*, with the §7 conditions); TGIF testing (*reserved*, currently restricted); TGIF sdxl-fr / ps-sp (*reserved* unseen editors); LaMa on TGIF test originals (*reserved*) | image-level TPR at fixed FPR, **spliced and full-regeneration reported separately**; localisation pixel/patch F1 and IoU (IGNORE excluded) | mask-area bins; robustness grid; calibration |
| **Non-AI manipulation indicator** | TGIF-training-derived non-AI edits (Telea, NS, copy-move, splice; *dev*, 961 files); TGIF-testing-derived non-AI edits (*reserved*); CASIA / IMD2020 (*later*, licence check) | TPR at fixed FPR; **rate of non-AI edits wrongly called AI** (AI-axis FPR on non-AI edits) | localisation F1 / IoU |
| **Fully vs partial confusion** | combined evaluation sets containing both classes (F2 F + TGIF P), domain-balanced (§8 R3) | confusion matrix between the two AI classes | per-editor breakdown |
| **Uncertain (abstention)** | the evaluation sets above | coverage (share decided) and selective risk (error on decided), per class and per condition | abstention rate on authentic images; calibration of retained decisions |
| **Overall "authentic"** | authentic images from both domains (F2 A, TGIF orig) | overall FPR (wrongly flagged AI or manipulated) | per-domain, per-condition |

**Common rules:**
* grouped splits by source photo;
* reserved sets used once, under a pre-registered protocol;
* confidence intervals by grouped bootstrap (as in `ai_detection_module/phase2_metrics.py`);
* no metric pooled across classes as a headline.

## 6. Proposal: selecting operating points, coverage and uncertainty criteria (ADR-4)

1. **Policy targets come from you, not from data.** For each claim you set:
   * the maximum acceptable authentic false-positive rate for a *fully AI* claim and for a *partially AI* claim;
   * the maximum acceptable rate of non-AI edits called AI;
   * the minimum coverage (share of images decided);
   * the maximum selective risk (error rate among decided images);
   * whether limits apply pooled or per registered condition (worst case).

   These are value judgements about the cost of a false accusation versus a missed detection.
2. **Feasibility check before anything is fixed.** For each target, compute the minimum sample size that can certify it.
   * Example: certifying FPR ≤ L at 95% confidence with zero observed errors needs about 3/L authentic images, the "rule of three".
   * Simulate the selection rule on synthetic, exchangeable scores, as F3 did, to check the false-pass and power rates.
   * Lesson from F2 and the R3-D10-b erratum: point-estimate threshold rules fail held-out more often than their nominal rate. Use a **finite-sample-conservative** rule (an upper confidence bound on FPR, or a conformal quantile).
3. **Selection rule, applied on validation data only.**
   * For each claim, choose the threshold as the most permissive one whose upper confidence bound on the relevant false-positive rate stays within the limit (Neyman–Pearson style, per condition if required).
   * Choose the abstention band with a risk-controlling procedure (conformal risk control or learn-then-test). It keeps the error on decided images within the target with stated confidence.
   * Report the resulting coverage. If the coverage target is not met, that is a **reported failure**, not a reason to loosen the targets after seeing the data.
4. **Uncertainty criteria.**
   * Per-class and per-condition calibration: equal-count ECE and reliability diagrams.
   * Risk–coverage curves; abstention reasons logged.
   * Reliability flags may trigger abstention only if validation shows they identify higher-error images, and they must not leak class information (F1/F2 estimator leakage lesson).
5. **Freeze, then confirm once.**
   * Targets, rules and thresholds are frozen and hashed before any reserved set is opened.
   * Confirmation on the reserved set is single-use.
   * The result is reported as PASS or FAIL against the targets.

## 7. Local-branch data: permission check

Sources checked:
* recorded restriction (your wording): **"Do not parse or analyse validation, FLUX, TGIF testing, Tier B or the 28 reserved test photos"**;
* reserved-set decisions (TGIF sdxl-fr / ps-sp; LaMa);
* F1/F2/R3-D9/F3 protected sets;
* licences (`docs/PHASE2_PARTIAL_EDIT_PLAN.md` §1);
* on-disk inventory: names and counts only.

| Data | On disk | Permitted for local-branch development? | Notes |
|---|---|---|---|
| TGIF **training**: originals, masks, **sd2-fr** | orig 450, masks 24,400, sd2-fr 300 | **Yes, with conditions C1 and C2** | licence CC BY-SA 4.0 (dataset), MS-COCO CC BY 4.0; not covered by the "TGIF testing" restriction |
| TGIF **training sd2-sp** (spliced AI edits) | **12 files only** | permitted, but **insufficient** | the training download was interrupted in the M1 pilot. More data needs a download (about 18.6 GB for sd2-sp across splits): a separate approval (C3) |
| TGIF **validation** | masks only (3,410); no images | **unresolved (D3)** | your restriction says "validation"; it was written about the run-3 validation photos (C), and TGIF validation is not named. Needs your ruling. Alternative: grouped validation folds inside TGIF training |
| TGIF **testing** (all variants) and **LaMa** outputs (generated on TGIF test originals) | orig 249, sd2-sp 210, sd2-fr 168, … | **No** | "TGIF testing" restriction. Only a later, approved, single-use confirmatory test |
| TGIF **sdxl-fr, ps-sp** (both splits) | present | **No** | reserved unseen-editor tests (F1/F2/R3-D9 records; partial-edit plan). ps-sp is Adobe Firefly, i.e. AI |
| TGIF-derived **non-AI edits**, training | 961 files (`data/tgif_derived/nonai/training`) | **Yes** | derived by our code from TGIF training originals |
| TGIF-derived non-AI edits, testing | 680 files | **No** | derived from TGIF testing |
| TGIF-derived change maps | training 888 / testing 618 | **No** (by ADR-3, not by restriction) | reference-aware artefacts; outside the detector |
| `data/external/tgif_sample/` | present | **Not until verified (D4)** | its split membership is unverified |
| OpenSDI sample (`data/opensdi_sample/`, 180 rows, OpenSDI *train*) | present | yes, for exploratory development only | CC BY-SA 4.0. Run-2 gate FAIL 0.863 (processing shortcut). OpenSDI *test* stays an external set |
| F2 S fully-AI / authentic photos (119) | present | yes, as uniform-map examples | F3's input data. Reading them does not affect F3, but F3's protected C/X/T sets must stay untouched |
| SuSy external sample | present | not for development | already used for the CIFAKE external test (worn) |

**Conditions:**
* **C1, the F3 / F1 / F2 protected set "E".** E is up to 40 sd2-sp + 40 sd2-fr images from the **TGIF training split** (`experiments/aawf_f1/aawf_f1/core.py`, `experiments/r3d9/aawf_r3d9/core.py`).
  * They were exploratory second looks for the global detectors, and F3 guards their feature files as protected until its freeze.
  * Using TGIF training images for the local branch does not touch F3's files (`data/incoming/aawf_fusion_p1/features/E`) or code.
  * But those 80 photos should be **excluded from local-branch validation and test**, and preferably from training, so that the E records stay interpretable.
  * Identifying them requires reading the E selection record, which belongs to an F3 protected set. **This needs your ruling (D5)** before any use of TGIF training data.
* **C2, source-photo isolation is already verified.** The run-3 leakage record (`data/colab_runs/phase2_run3_validation/work_cpu/reports/f2_leakage.json`) reports, for all 230 F2 photos (S, validation, test candidates, FLUX):
  * `tgif_any_split = 0`, `f2_groups_in_tgif = 0`, `groups_in_multiple_splits = 0`, `ok = true`.

  Only these aggregate fields were read. So TGIF images share no COCO source photo with the reserved test candidates or the validation photos: training on TGIF cannot leak into Tier A.
* **C3, more TGIF training data.** Needed for sd2-sp, and probably for scale: a download needs approval. Download only the *training* split, never testing. sdxl-fr and ps-sp may be skipped entirely.

## 8. Risks, assumptions and unresolved decisions

**Risks:**

| # | Risk | Mitigation |
|---|---|---|
| R1 | **Small and worn data:** 119 global-branch photos; validation viewed three or more times | confirmatory claims only on reserved or fresh sets (Tier A once; Tier B) |
| R2 | **Smoothness shortcut** in F2 data (gate 0.8345 vs 0.65) | disclose; S1 after F3; never claim generator evidence from clean separation alone |
| R3 | **Domain shortcut between datasets.** Partial edits come from TGIF (COCO val2017, TGIF processing); fully-AI images come from F2 (COCO train2017, our processing). Run 2 measured TGIF-A vs COCO-train-A separability of 0.76. A combined model could learn "which dataset" instead of "which class" | authentic images from **both** domains in every comparison; domain-probe AUC reported; per-domain metrics; fully-vs-partial evaluated only on domain-balanced sets |
| R4 | **Too few spliced AI edits** (12 sd2-sp training files) | approved training-split download (C3) |
| R5 | **Global and local scores both move on full-regeneration edits**, blurring fully vs partial | explicit sd2-fr cases in the decision-layer validation; separate reporting |
| R6 | **Non-AI edit hard negatives come from our own generator** (Telea, NS, copy-move, splice), not real-world editing | external non-AI sets (CASIA, IMD2020) after licence checks; report as a limitation |
| R7 | **Threshold transfer to new photos is poor** (F2: validation wFPR 0.262 vs S 0.123) | conservative selection rule (§6); single-use confirmation |
| R8 | **Reliability flags leak class information** (estimator leakage 0.63–0.88) | abstain-only use; leakage test before adoption |
| R9 | **Scope creep from F3:** using F3's result as evidence for the full system | F3 is reported only for its registered question (degradation-aware global heads) |

**Assumptions:**
* **A1.** TGIF's official splits are disjoint by COCO id (recorded: 1,558 / 341 / 343 ids, zero overlap).
* **A2.** TGIF licence terms (CC BY-SA 4.0) permit research training use with attribution and share-alike of derived datasets. Confirm before any publication of derived data.
* **A3.** The `labels.py` taxonomy is accepted (sd2-fr = partial; LaMa = AI).
* **A4.** The F2 S photos can serve as local-branch fully-AI examples without affecting F3.

**Unresolved decisions (yours):**

| ID | Decision |
|---|---|
| D1 | Approve or modify ADR-0 to ADR-5 |
| D2 | Output naming: is "no AI involvement detected" acceptable for the AI axis, with "authentic" reserved for the overall statement (ADR-2)? |
| D3 | Is the **TGIF validation split** covered by your "validation" restriction? If not, may it be downloaded for local-branch model selection? |
| D4 | May `data/external/tgif_sample/` be checked for split membership (names only), or should it be excluded? |
| D5 | May the E selection record be read **only to exclude** those ≤ 80 photos from local-branch splits (ids not otherwise used)? Or should all TGIF training sd2 images in E's categories be avoided? |
| D6 | Approve a TGIF **training-split** download for sd2-sp (C3)? |
| D7 | The policy targets in §6.1 (false-positive limits, coverage, selective risk; pooled or per condition) |
| D8 | Is external non-AI data (CASIA, IMD2020) wanted, subject to licence checks? |

## 9. Preservation and governance

* **Records.** No F1, F2 or F3 record, preregistration, threshold, gate, approval record or package is changed by this ADR.
* **F3.** B7/T0(b) stays PENDING with the custodian, and P7 stays unauthorised.
* **Standing restrictions.** CP2 and Phase 3 are not approved; gate 0.65 and the 0.8345 FAIL stand; reserved conditions and data are untouched; blockchain is deferred.
* **No implementation step** (documentation re-wording, downloads, local-branch training, integration module) begins before you approve the relevant decisions.

## 10. Review record (user review, 2026-12-01)

**Status of every decision: conditionally accepted in principle; formal approval pending.**

| Decision | Review outcome |
|---|---|
| ADR-0 | Terminology accepted: AAWF = fusion of global detection evidence; adaptive weighting remains unproven |
| ADR-1 | ELA as local evidence only accepted; global use needs a separate pre-registered experiment |
| ADR-2 | Two independent output axes accepted. The AI-axis outcome is worded **"No AI involvement detected"**. It is **not** an overall authenticity guarantee (D2 resolved) |
| ADR-3 | Deferral of reference-aware comparison, together with ownership verification, accepted |
| ADR-4 | Evidence-based operating-point procedure accepted; no numerical targets are invented |
| ADR-5 | Uncertainty as abstention accepted; evaluated by coverage and error among decided images |

**Data restrictions recorded by this review** (they replace the open items D3–D6 and D8 in §8):
* The protected set-E record is **not** accessed. An authorised exclusion procedure is to be proposed (`reports/AAWF_ARCHITECTURE_DATA_GOVERNANCE_REVIEW.md` §4.3).
* `frozen_test_split.json` is not accessed.
* Restricted testing images and their contents are not inspected.
* TGIF validation data is not used until its permission status is explicitly confirmed.
* `data/external/tgif_sample/`: a filename-only inspection may be *prepared*, but it stops if it would reveal restricted test-split membership or protected information. The assessment and the recommendation to exclude it are in the governance review §4.2.
* There is no TGIF training-split download yet.
* CASIA and IMD2020 are not downloaded or used yet.

**Still open:** D1 (formal approval), D7 (policy targets; see the governance review §7), the D3 confirmation (TGIF validation) and the set-E procedure choice.

## 11. Decision record (user decisions, 2026-12-01, later)

| ID | Decision |
|---|---|
| **D1** | **ADR-0 to ADR-5 APPROVED as architecture and terminology decisions.** This does **not** authorise implementation, model training, fitting, downloads, experiments, or changes to existing research approvals |
| D3 | TGIF validation data is **not used**. Status stays **pending** until permission and data-governance requirements are explicitly confirmed |
| D5′ | Conservative **category quarantine**, approved in principle. Only an authorised person responsible for F3 governance may inspect the E-stage selection settings. The set-E record, its outputs and `frozen_test_split.json` are not accessed. Claude and unauthorised researchers do not inspect protected information. Only the minimum category-level exclusion is communicated. If safe exclusion cannot be established: stop and report the blocker. Procedure: `docs/F3_SET_E_CATEGORY_QUARANTINE_PROCEDURE.md` |
| D6 | The TGIF training-split download stays **deferred**. Proposal only: `docs/TGIF_TRAINING_DOWNLOAD_PROPOSAL.md` |
| D7 | No numerical targets are invented. Decision document for the research team: `docs/OPERATING_POINT_DECISIONS_FOR_RESEARCH_TEAM.md` |
| D8 | CASIA and IMD2020 are not downloaded. Licence and suitability review from public documentation: `docs/EXTERNAL_NONAI_DATASETS_LICENCE_REVIEW.md` |
| D9 | `data/external/tgif_sample/` is **excluded entirely**; its file names and contents are not inspected |
| D10 | Bridging data is **needed in principle**. Proposal only (no generation, download or modification): `docs/BRIDGING_DATASET_PROTOCOL_PROPOSAL.md` |
| Priority | The current local partial-edit data (12 spliced files, one category) must **not** be presented as evidence of partial-edit detection. Readiness report: `reports/DATA_READINESS_REPORT.md` |
