# AAWF-F3 design-text inconsistencies: dated note (P6, 2026-12-01)

**Status:** a note only.

**Unchanged by this note:**
* design v5: `docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md`, sha256 `d37a044b…`;
* amendment A1 rev. 2: `c007c99d…`;
* the P2 record: `38530bd2…`;
* thresholds, criteria, configuration (`9d24004f…`) and every P2 decision.

**What it does.** It lists where the locked texts disagree with each other or with the implementation. For each item, it states whether the disagreement affects the implementation or the interpretation.

**Separate approval needed.** Item 2 could change how a registered gate (T0(b)) is satisfied. It is reported for separate approval and has **not** been resolved.

**Requested in:** P2 record §"Deferred to later phases" ("T0(b) test-candidate mechanism …; dated note on design-text inconsistencies (§3 'D3 not used', §3 test-id refusal, §10 counts/runtime)").

## Summary

| # | Topic | Affects implementation? | Affects interpretation? | Needs your decision? |
|---|---|---|---|---|
| 1 | §3 "D3 not used" vs §4.1 / R7: D3 is fitted | no (code follows §4.1 / R7) | no (D3 never enters RF@0.05) | no |
| 2 | §3 test-id refusal vs the standing access restriction (and §6.1 wording) | **yes**: T0(b) cannot PASS as registered | **yes**: the meaning of "T0(b) PASS" | **yes** |
| 3 | §3 / §6.1 "input folder `aawf_fusion_p1/` only" vs §3 table and code reading `aawf_fusion_p2/` | no (code reads S-scope `aawf_fusion_p2/` files, hash-verified) | wording only | no (confirmation suggested) |
| 4 | §3 "measurements never model inputs" vs the F2 condition estimator fitted on them | no (frozen F2 code path, unchanged) | no for the criteria; wording only | no |
| 5 | §3 "every file verified (244 files)" vs S-scope-only verification before the freeze | no (S scope only, by design of T0(d)) | no | no |
| 6 | §10 fit counts ("about 27,000", "2 heads") vs 77,220 level-0 fits | no | no (resource planning) | no |
| 7 | §10 runtime and Colab vs P2-D10 / P5 (laptop, 3.5–7 h) | no (P2-D10 already supersedes) | no | no |

## 1. "D3 not used" (§3) vs D3 fitted on the F2 code path (§4.1, R7)

* **Documents:** design v5 §3 "Notes on the inputs"; §4.1 table row "Other components on the F2 code path"; review response R7 (header table).
* **What they say:**
  * **§3:** "Not used: … R3-D9 aligned CLIP (D3), dropped as weak: F2 AUC 0.737".
  * **§4.1:** "aligned CLIP (D3, clean-trained, R3-D9 recipe) and the condition estimator run as in F2 but do not enter RF@0.05 | identical (D3 stays clean-trained in both arms)".
  * **R7:** "Both stay in both arms unchanged (clean-trained D3; estimator run but unused). Neither enters RF@0.05."
* **Why inconsistent:** §3 reads as if D3 is never used. §4.1 and R7 state that D3 is fitted and scored in every arm.
* **Implementation:** follows §4.1 / R7.
  * `core.DA_DETECTORS = ["D1", "D2"]` and `level0.fit_detector`: D3 is always clean-trained.
  * D3 accounts for one third of the level-0 fits (`FITS_PER_OUTER_FOLD = 495` = 3 heads).
* **Effect:**
  * **Implementation:** none.
  * **Interpretation:** none, because RF@0.05 weights act on the D1 and D2 columns only.
  * **Wording:** §3 should be read as "not used **in the primary fused score**". No change to the registered design is proposed.

## 2. Test-candidate id refusal (§3) vs the standing restriction; §6.1 T0(b)

* **Documents:**
  * design v5 §3 "Notes on the inputs";
  * §6.1 T0 (b);
  * P1 decision D7 (spec field `decisions_2026_11_30.D7`);
  * P1 decision review §4 (T0(b) a hard precondition);
  * P2 record (T0(b) "must PASS before execution (P6)");
  * the standing user restriction "never access … the 28 reserved photos / the test-split id list".
* **What they say:**
  * **§3:** "the 28 test candidates, which have no stored features: the package asserts their absence and refuses any id from `frozen_test_split.json`".
  * **§6.1:** "(b) Test-candidate ids are absent."
  * **D7:** "T0(b) test-candidate id check deferred to P6; the reserved id list is not read."
* **Why inconsistent:** "refuses any id from `frozen_test_split.json`" requires reading that list. The standing restriction forbids reading it. §6.1 states only the outcome ("absent"); §3 prescribes the mechanism.
* **What P6 implemented** (`aawf_f3/t0b.py`, not run on the real inputs):
  * Structural checks B1–B6, which never read the list:
    * B1: S partition (119 photos, training split, training generators, unique groups);
    * B2: A/V rows of every S photo consistent;
    * B3: no S group shared with any non-training manifest row (count only);
    * B4: review records list feature sets S/C/X/E only, and no test set or test-split file;
    * B5: the feature directories are S/C/X/E only;
    * B6: guards refuse the test-split path and non-training rows.
  * B7, the registered §3 id-list comparison, is **NOT PERFORMED**. Its rule is `PENDING_DECISION`, so T0(b) is **PENDING** and F3 execution stays refused in code.
* **Effect:**
  * **Implementation: yes.** T0(b) cannot reach PASS as the §3 text is written without lifting a standing restriction.
  * **Interpretation: yes.** What "T0(b) PASS" certifies depends on the choice below.
* **Options for your decision** (none implemented):
  * **(a)** Accept B1–B6 as the T0(b) mechanism. This is a dated interpretation of §3 ("asserts their absence") without the id-list comparison. Code change: `t0b.ID_LIST_RULE = "STRUCTURAL_ACCEPTED"`, which needs a new package/spec hash. Limitation: B3 rests on the manifest metadata (split field) of the run-3 archive, which is also what defines the partition. It does not cross-check against the independently frozen list.
  * **(b)** Authorise a narrowly scoped read of `frozen_test_split.json` by the checker only. The ids would stay in memory, be compared with the 119 S groups, and only the overlap count would be reported. Not implemented; it would lift part of the standing restriction.
  * **(c)** Another mechanism you specify.

## 3. "Input folder `aawf_fusion_p1/` only" vs reading `aawf_fusion_p2/`

* **Documents:** design v5 §3 table (rows 1 and 4) and §3 notes; §6.1 T0 (a); `aawf_f3/inputs.py`; `aawf_f3/core.py`.
* **What they say:**
  * **§3 notes:** "Authorised input folder: `data/incoming/aawf_fusion_p1/` only."
  * **§6.1 T0 (a):** "all input hashes equal the F1/F2 review records; the input folder is `data/incoming/aawf_fusion_p1/` only".
  * **§3 table, row 4:** "F1/F2 folds, level-0 out-of-fold scores, frozen F2 models | … `data/incoming/aawf_fusion_p2/` | baseline reproduction (T1, T2)".
* **Why inconsistent:** two sentences say "p1 only". The same section's table and T0 (a) ("F1/F2 review records") rely on `aawf_fusion_p2/`.
* **What the code reads from `aawf_fusion_p2/`:** the T2 targets, plus the F2 E4 operating measurements (`features_op/S`). These enter the frozen F2 level-1 path in **every** arm, not only T1/T2. All of these are S-scope files, verified against the F2 review record (`e094099d…`). C/X/E are never opened before the freeze.
* **Effect:**
  * **Implementation:** none. The code follows the table and T0 (a).
  * **Interpretation:** none.
  * **Wording:** "p1 only" should be read as "the only authorised **F1** input folder; the F2 stored outputs come from `aawf_fusion_p2/`". Your confirmation is suggested but not required.

## 4. "Measurements never model inputs" (§3) vs the F2 condition estimator

* **Documents:** design v5 §3 table row 3; R7; frozen `aawf_f2/pipeline.py` (`make_rows`, `fit_level1`).
* **What they say:**
  * **§3:** "17 measurement features … | shortcut diagnostics only (§7); **never** model inputs".
  * **R7:** "condition estimator run but unused".
* **What the frozen code does:** `fit_level1` fits `ES.CellEstimator().fit(v, T["M"], T["Mop"], …)` on the stored measurements, so the estimator is a model with measurement inputs.
* **Why inconsistent:** "never model inputs" is literally untrue for the estimator. It holds for RF@0.05, D-AVG and every criterion.
* **Effect:**
  * **Implementation:** none. The frozen F2 code is unchanged by design (T1/T2 parity).
  * **Interpretation:** none for G1–G10.
  * **Wording:** §3 should be read as "never inputs of the evaluated scores".

## 5. "Every file verified (244 files)" vs S-scope verification

* **Documents:** design v5 §3 notes; §6.1 T0 (a) and (d); `inputs.verify_inputs`.
* **What they say:**
  * **§3:** "Every file is verified against `…/aawf_f1_review/review_record.json` (244 files)."
  * **§6.1 (d):** "C and X are not opened before the freeze."
* **What the code does:** it hashes only the S-scope files of each review record before the freeze. Hashing would open C/X/E files, which (d) forbids.
* **Effect:**
  * **Implementation:** none. The code applies the stricter (d).
  * **Interpretation:** none.
  * The C/X/E files are hash-checked by the post-freeze stage, which needs separate approval.

## 6. §10 fit counts vs the implemented design

* **Documents:** design v5 §10 "Fits (v3)"; P1 clarifications §7; spec field `expected_level0_fits_total`.
* **What they say:**
  * **§10:** "2 heads × 5 outer × (selection 32 + nested level-0 out-of-fold 4 × 33) × 3 seeds … **Total about 27,000 fits.**"
  * **Implementation:** 77,220 level-0 fits plus 5 propensity fits, because:
    * there are 3 heads (D3 included, item 1);
    * selection runs inside every inner fold, as F1 `level0_cross` does;
    * final models are fitted on all 119 photos (P1-D4);
    * LOFO re-selection;
    * B-LOGO is fitted (P1-D3).
* **Effect:**
  * **Implementation:** none. The counts follow the registered procedures and are checked in code.
  * **Interpretation:** none. §10 is labelled "estimates".

## 7. §10 runtime and Colab vs P2-D10 and P5

* **Documents:** design v5 §10 "Compute", "Runtime (v3)", "People"; P2 record (P2-D10); P5 report.
* **What they say:**
  * **§10:** "Free Colab CPU runtime (as for F1/F2), or the laptop"; "Expected 2–5 h on Colab CPU"; "your Colab run".
  * **P2-D10:** laptop `envs/f3_t2_py313`, `k-sky_t1`, not Colab. It supersedes §10 explicitly.
  * **P5:** about 3.5–7 h sequential on the laptop.
* **Effect:** none. Already resolved by P2-D10; recorded here for completeness.

## Not changed by this note

* No document text was edited.
* No threshold, criterion, configuration, P2 decision or registered gate was changed or reinterpreted.
* Items 1 and 3–7 are wording observations. Item 2 awaits your decision.
