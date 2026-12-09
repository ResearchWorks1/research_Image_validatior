# Phase 2 run 2 validation (run2_clean, generated 2026-11-21 11:35:17)

**Overall: FAIL**  (18 PASS, 7 FAIL, 3 BLOCKED)

**Stage K outputs were missing from the run and were rebuilt on the laptop from the saved parts:** reports/phase2_colab_pilot_report.json, manifests/phase2_colab_pilot_manifest.jsonl, manifests/nonai_failures.jsonl, manifests/nonai_fallback_set.jsonl, manifests/fclass_rejects.jsonl. Computed by `tools/validate_phase2_run2.py` from the imported run (manifests re-checked, not only the notebook's summaries). A successful backup is graded separately (area 7) and does not imply the data passed.
PASS = documented threshold holds; FAIL = it does not; BLOCKED = missing input, no approved threshold, or waiting for your decision.

## Findings (reviewed 2026-11-21)

**Verdict: Phase 2 is not ready for Phase 3.** Most of the TGIF, non-AI, leakage, label and backup criteria pass, and run 2
reproduces run 1 exactly. Class F fails its documented shortcut gate, LaMa still fails its reference check, and stage K's outputs were
not saved by the Colab run. No training has started; no label, split, frozen test row or threshold was changed.

### What passed
* **Reproducibility (1.1, 2.1):** run 2 matches run 1 exactly.
  * 3,598 common TGIF/N rows, with 0 pixel-MD5, class or validation-path differences.
  * The same 41 rejects and the same 29 copy-move failures.
  * The same wrong-category control: median 0.508, n = 419.
* **Leakage (1.3):** recomputed from the manifest, every count is 0.
  * No photo in more than one split (369 TGIF photos), and no exact duplicates within a split or class, or across them.
  * No splice donor taken from the same photo.
  * No F source photo that is also a TGIF photo.
* **Frozen test split (1.4):**
  * All 905 rows are present and no unapproved row was added.
  * The 10 D2 fallback rows that fall in the test split are flagged and excluded from evaluation.
  * `frozen_test_split.json` is byte-identical to the uploaded package.
* **Non-AI edits (2.1–2.4):**
  * 785 edits, as in run 1. The 29 failure records are unchanged.
  * 29 fallback edits are stored separately, each linked to its failure record (D2).
  * Every non-AI edit uses the same original and mask as its AI-edited counterpart.
  * Quality is within run 1's range.
  * No metadata shortcut between TGIF A, N and P: the largest single-feature AUC is 0.58. The N vs P probe gives 0.53 with the training loader.
* **OpenSDI scan (3.1):**
  * All 300,824 rows were scanned, and the result matches the packaged index.
  * The partially edited images are still classed as mixed: kept unverified and used only as an image-level external test.
* **Class F construction (3.2, 3.3):**
  * Selection and checks:
    * 3,000 pairs were selected and 6 rejected because the fake correlated with its source photo (NCC 0.62–0.67).
    * In the 2,994 kept pairs, the highest NCC is 0.589 and the median 0.03.
    * 40 of 40 source photos are pixel-identical to the COCO train2017 originals.
  * Splits: 2,123 training, 460 validation and 411 test-candidate, by photo.
  * Isolation: no photo in more than one split, and 0 overlap with OpenSDI-test, TGIF, CocoGlide and SuSy.
* **Labels (6.1, 6.2):**
  * All 9,615 rows are consistent with their edit kind and source.
  * D1 is applied: the 52 shift-corrected rows have `pixel_eval = False`.
  * All four classes are present in training and validation.
* **Archives (7.1, 7.2):**
  * All 5 archives (9,514 files) were re-checked on the laptop: every checksum matches.
  * Every path in the image lists is either in an archive or in the raw TGIF checksum list.

### What failed, and why
1. **F shortcut gate (4.1): FAIL.**
   * A simple pixel-statistics probe tells F from its own source photos with AUC 0.86 after matched preprocessing (gate ≤ 0.65).
     For comparison: raw 0.93, training loader 0.82, canonical 0.845. Run 1 gave 0.78–0.82.
   * One feature carries it: `hf_ratio`, the share of high-frequency energy, at 0.87 on its own.
   * The laptop diagnostic (`tools/diag_f_jpeg_quality.py`, output in `data/colab_runs/phase2_run2_clean/analysis/`) checked the encoding:
     * Fakes were re-saved at JPEG quality 70–99 and are about 584×440, at 0.25 bytes/pixel.
     * Their source photos are COCO originals at quality 90 or 96, 640×480, at 0.57 bytes/pixel.
     * **Among fakes and photos saved at the same JPEG quality (90 or 96), the fakes still have much less high-frequency energy**
       (0.32–0.35 against 0.47–0.51).
   * So JPEG quality does not explain the cue. It may be the generator (SD1.5 decoder smoothing) or the resizing OpenSDI applied.
     OpenSDI's data alone cannot tell these apart.
   * A detector trained on this F could learn "OpenSDI processing" rather than "AI-generated".
2. **Source-domain cue (4.2): BLOCKED** (no approved threshold).
   * OpenSDI's real photos are themselves separable from TGIF's real photos: AUC 0.76 after matched preprocessing. F against TGIF A, N and P gives 0.92.
   * Part of any "F" signal across datasets is therefore the dataset, not AI. Pairing F with its own source photos in training only partly offsets this.
3. **F metadata (4.3): FAIL** (expected).
   * In the stored files, format, size and bytes/pixel separate F almost perfectly (AUC up to 1.0).
   * Any Phase 3 loader must normalise these. Result 1 shows that normalising is not enough on its own.
4. **LaMa reference (5.1): FAIL**, 23.06 dB, the same as run 1 because the code was unchanged. The exclusion held (5.2 PASS): 0 LaMa rows.
   * **The diagnosis found the likely cause.** Feeding the image in **BGR** channel order, with the mask **dilated by 15 px** and bilinear
     resizing, gives **35.6 dB** overall: 43.7 dB outside the mask and 25.2 dB inside.
   * Every top variant uses BGR with dilation 15. The fix is proposed below and **has not been applied**.
5. **Run state (7.3 → 8.1): FAIL.**
   * The final `work_state.tar` lacks stage K's five outputs: the main report, the full manifest, the non-AI failures, the fallback set and the F rejects.
   * Stage K evidently did not finish on Colab, although stages J and L did.
   * Its outputs were **rebuilt on the laptop** (`tools/rebuild_stage_k.py` → `data/colab_runs/phase2_run2_clean/reconstructed/`).
     The rebuild used the same code and the same saved per-unit results, and every step ran without error.
   * So the Colab failure cause is unknown. The error text is still in the Colab tab if it is open.
   * Every criterion above that uses the manifest relies on this rebuild. The validator lists the rebuilt files under 0.1.

### Class balance (shown for your decision; no threshold is approved)
| Split | A | N | P | F |
|---|---|---|---|---|
| training | 2,309 (186 TGIF + 2,123 F sources) | 385 | 1,163 | 2,123 |
| validation | 568 | 204 | 647 | 460 |
| testing (frozen) | 94 | 196 | 615 | 0 |
| test candidate (F, pending approval) | 411 | 0 | 0 | 411 |

N is 6 % of training rows, and most training A rows are OpenSDI source photos. The weighting is a Phase 3 design question, and the D4 expansion would raise N and P.
(Testing P is 615, against 655 in run 1, because run 1 included 40 LaMa rows that should not have been accepted.)

### Decisions needed from you
1. **Class F (blocks R3).** The options in readiness report §5.8:
   * **a.** Generate F ourselves from COCO train2017 captions with openly licensed models (SD2, SDXL, FLUX-schnell), saved losslessly through the same
     size pipeline as TGIF. This removes the encoding and resizing confounds by construction. It needs a GPU runtime. *Recommended.*
   * **b.** SID-Set, after verifying its licence.
   * **c.** Keep OpenSDI F with the gate failure documented and used only as an external test. Not recommended for training.
   * The 0.65 gate is **not** proposed for change.
2. **LaMa (R2).** Either apply the BGR + dilation-15 convention and re-run only the reference check on Colab (a few minutes), or drop LaMa.
3. **Stage K (R1).** Either accept the laptop rebuild as the run-2 record, or resume `run2_clean` on Colab so stages K and L run there.
   The resume takes about 30–45 min because the raw TGIF is downloaded again.
4. **Source-domain threshold (4.2)** and **F in the frozen test split (6.3).** Both matter only after decision 1.
5. **D4/D5 scale.** Unchanged; see `docs/PHASE2_DATASET_SCALE_PLAN.md`.

## Criteria
| # | Area | Criterion | Status | Rule |
|---|---|---|---|---|
| 0.1 | inputs | Run-2 reports and manifests present | **PASS** | all 9 key reports + manifests unpacked from work_state.tar |
| 1.1 | TGIF | Accepted/rejected TGIF pairs reproduce run 1 exactly | **PASS** | exact: same sample ids accepted and rejected, identical P/A pixel MD5s, validation paths and classes ([run 2, run 1]) |
| 1.2 | TGIF | Every reject recorded with reason and review sheet; rejects stay quarantined (D3) | **PASS** | every reject has a reason; every validation-stage reject has an existing review sheet; no reject id accepted |
| 1.3 | TGIF | No split leakage (photo-level) and no exact duplicates | **PASS** | recomputed from the manifest: 0 for every count (official TGIF COCO-id splits) |
| 1.4 | TGIF | Frozen test split intact (905 rows / 83 photos) and guard clean | **PASS** | all 905 frozen rows present, no unapproved extra test rows, frozen file unchanged |
| 1.5 | TGIF | Wrong-category mask negative control reproduces run 1 | **PASS** | same median as run 1 (deterministic sample); BLOCKED if not reported |
| 2.1 | non-AI | Non-AI generation counts and the 29 failure records reproduce run 1 (D2: preserved) | **PASS** | exact: same made count, same failure pairs/method/reason ([run 2, run 1]); N MD5 changes are reported, not graded |
| 2.2 | non-AI | D2 fallback set is separate, traceable and kept out of test evaluation | **PASS** | every fallback row links to a preserved failure, is marked __fallback, lives under fallback/; testing rows not evaluated |
| 2.3 | non-AI | Non-AI edits use the same original + mask as their matched AI edits; quality within run-1 range | **PASS** | invariant: identical original and mask as matched P (all N incl. fallback); original N set not below run 1's minimum ([run 2, run 1]); fallback quality shown |
| 2.4 | non-AI | No metadata shortcut between TGIF A / N / P | **PASS** | shortcuts-module flags (TGIF rows only) must be empty; run 1 recomputed max 0.58; N vs P probe shown [run 2, run 1] |
| 3.1 | OpenSDI | OpenSDI scan complete and consistent with the packaged index; partial edits stay unverified | **PASS** | all 300,824 rows scanned (run 1 count); index identical; partial = mixed -> unverified_partial, no pixel labels |
| 3.2 | OpenSDI | Class F photo-level isolation and pairing | **PASS** | recomputed: every F has its source photo in the same split; 0 overlap with every held-out id set |
| 3.3 | OpenSDI | F source verification (fake unrelated to its source; source = COCO train2017) | **PASS** | every accepted F has NCC < 0.6; COCO pixel check verified; BLOCKED if COCO unreachable |
| 4.1 | F shortcuts | F gate: pixel-statistics probe, F vs same-source A, matched preprocessing | **FAIL** | readiness report section 5: probe AUC <= 0.65 (the notebook's 0.65-0.75 'WARN' band counts as FAIL here) |
| 4.2 | F shortcuts | Dataset/source-domain cue: OpenSDI images vs TGIF images after matched preprocessing | **BLOCKED** | no approved threshold: PASS only if <= 0.65 (the F gate value); otherwise BLOCKED for your decision on mitigation |
| 4.3 | F shortcuts | F metadata (size, format, bytes/pixel) in the stored files | **FAIL** | shortcuts-module flags must be empty on raw metadata; a FAIL makes the matched loader a hard Phase 3 requirement |
| 5.1 | LaMa | LaMa reference check (Carve/LaMa-ONNX model card output) | **FAIL** | >= 30.0 dB ([run 2, run 1]) |
| 5.2 | LaMa | LaMa exclusion enforced while the reference check fails; diagnosis preserved | **PASS** | below 30 dB: 0 LaMa rows and not accepted for evaluation; never in training |
| 6.1 | labels | Labels consistent with edit kind and source; unchanged from run 1; D1 applied | **PASS** | image class derived from edit_kind (labels.EDIT_KINDS); TGIF -sp/-fr mapping; F only OpenSDI entire/fake; D1: 52 rows pixel_eval False |
| 6.2 | labels | All four classes present in training and validation | **PASS** | A, N, P, F each > 0 in training and validation (balance itself has no approved threshold: shown for decision) |
| 6.3 | labels | Class F in the frozen test split | **BLOCKED** | waits for your approval (frozen test split is not changed without it) |
| 7.1 | backup | Dataset archives: tar sha256 and every member's sha256 match their manifests | **PASS** | recomputed on the laptop by tools/import_phase2_run.py; BLOCKED for archives not downloaded |
| 7.2 | backup | No missing files: every manifest path is in an archive (derived) or in the raw sha256 list (TGIF) | **PASS** | every derived image / change map / review sheet referenced by a row is inside its archive manifest |
| 7.3 | backup | Run state saved: work_state.tar complete, previous state kept, backup index clean | **FAIL** | work_state.tar has all key reports; every archive in backup_index uploaded/verified (empty LaMa archive allowed) |
| 8.1 | readiness | R1: persistent, reproducible rerun with corrected reports | **FAIL** | readiness report section 8, R1 |
| 8.2 | readiness | R2: LaMa >= 30 dB, or LaMa dropped from the external tests | **BLOCKED** | readiness report section 8, R2: BLOCKED = check failed, exclusion holds, your decision needed |
| 8.3 | readiness | R3: class F built, verified and through the shortcut gate | **FAIL** | readiness report section 8, R3 |
| 8.4 | readiness | Phase 2 ready for Phase 3 (R1-R3); R4 (scale) and R5 (evaluation protocol) still needed before training | **FAIL** | Phase 3 can start when R1-R3 pass (readiness report section 8) |

## Run 2 vs run 1
| Metric | Run 2 | Run 1 |
|---|---|---|
| TGIF edited images seen | `2466` | `2466` |
| TGIF valid pairs | `2425` | `2425` |
|   primary / shift-corrected | `{"primary": 2373, "shift_corrected": 52}` | `{"primary": 2373, "shift_corrected": 52}` |
| TGIF rejects | `41` | `41` |
| Wrong-category control median AUC | `0.5076388051300607` | `0.5076388051300607` |
| Non-AI made / failed | `[785, 29]` | `[785, 29]` |
| D2 fallback rows | `29` | `"n/a"` |
| Groups per split | `{"training": 2301, "testing_candidate": 411, "validation": 568, "testing": 83}` | `{"external_or_candidate": 400, "validation": 108, "training": 178, "testing": 83}` |
| Class F rows (train/val/test-candidate) | `{"training": 2123, "testing_candidate": 411, "validation": 460}` | `"100 candidate sample only"` |
| F gate probe AUC (matched) | `0.8626` | `"canonical 0.78-0.82"` |
| N vs P probe AUC (loader) | `0.5336` | `0.518` |
| LaMa reference PSNR (dB) | `23.06` | `23.06` |
| LaMa rows produced | `0` | `40` |
| Storage | `"local directory"` | `"VM disk only (lost)"` |
| Stage seconds | `{"A_fetch": 1008.1, "B_pair_validate": 699.1, "D_nonai": 407.2, "E_opensdi_scan": 1414.9, "FB_fclass": 221.2, "H_shortcuts": 306.2, "I_lama": 190.0, "L_backup": 64.6}` | `{"A_fetch": 365.2, "B_pair_validate": 783.3, "D_nonai": 420.3, "E_opensdi_scan": 554.9, "G_opensdi_sample": 32.1, "H_shortcuts": 270.4, "I_lama": 501.4}` |

## Evidence per criterion

### 0.1 Run-2 reports and manifests present: PASS
```json
{
 "missing_reports": [],
 "rebuilt_on_laptop_from_parts": [
  "reports/phase2_colab_pilot_report.json",
  "manifests/phase2_colab_pilot_manifest.jsonl",
  "manifests/nonai_failures.jsonl",
  "manifests/nonai_fallback_set.jsonl",
  "manifests/fclass_rejects.jsonl"
 ],
 "manifest_rows": 9615,
 "rejects": 41,
 "nonai_failures": 29,
 "fallback_rows": 29,
 "run_id": "run2_clean",
 "store": "local directory",
 "generated": "2026-11-21 11:35:17"
}
```

### 1.1 Accepted/rejected TGIF pairs reproduce run 1 exactly: PASS
```json
{
 "edited_seen": [
  2466,
  2466
 ],
 "valid_pairs": [
  2425,
  2425
 ],
 "valid_by_path": [
  {
   "primary": 2373,
   "shift_corrected": 52
  },
  {
   "primary": 2373,
   "shift_corrected": 52
  }
 ],
 "rejects": [
  41,
  41
 ],
 "rejects_by_stage_criterion": {
  "testing|validation|sd2-fr|diff-mask AUC # < #": 3,
  "training|pair_lookup|sd2-fr|no same-size original for #x# in category folder": 12,
  "training|validation|sdxl-fr|diff-mask AUC # < #": 25,
  "validation|validation|sdxl-fr|diff-mask AUC # < #": 1
 },
 "comparison": {
  "common": 3598,
  "accepted_only_now": 0,
  "accepted_only_run1": 0,
  "rejects_only_now": [],
  "rejects_only_run1": [],
  "pixel_md5_differs_by_class": {},
  "validation_path_differs": 0,
  "image_class_differs": 0
 }
}
```

### 1.2 Every reject recorded with reason and review sheet; rejects stay quarantined (D3): PASS
```json
{
 "rejects": 41,
 "without_reason": [],
 "review_sheet_listed_but_missing": [],
 "without_review_sheet_field": 12,
 "validation_rejects_without_sheet": [],
 "by_stage": {
  "validation": 29,
  "pair_lookup": 12
 },
 "reject_ids_also_accepted": [],
 "verdicts": {
  "unresolved": 27,
  "null": 12,
  "possible_mismatch": 2
 }
}
```

### 1.3 No split leakage (photo-level) and no exact duplicates: PASS
```json
{
 "tgif_groups": 369,
 "groups_in_multiple_splits": 0,
 "examples": [],
 "rows_not_in_official_tgif_split": 0,
 "exact_duplicate_sets": 0,
 "cross_split": 0,
 "cross_class": 0,
 "splice_donor_same_photo": 0,
 "fclass_groups_that_are_tgif_photos": 0,
 "groups_per_split": [
  {
   "training": 2301,
   "testing_candidate": 411,
   "validation": 568,
   "testing": 83
  },
  {
   "external_or_candidate": 400,
   "validation": 108,
   "training": 178,
   "testing": 83
  }
 ]
}
```

### 1.4 Frozen test split intact (905 rows / 83 photos) and guard clean: PASS
```json
{
 "guard_recomputed": {
  "frozen_rows": 905,
  "present": 905,
  "missing": 0,
  "extra_d2_fallback_rows": 10,
  "extra_other": 0,
  "ok": true
 },
 "guard_in_run": {
  "present": 905,
  "missing": 0,
  "extra_other": 0,
  "ok": true
 },
 "frozen_file_sha256_matches_uploaded_package": true,
 "frozen_groups": 83
}
```

### 1.5 Wrong-category mask negative control reproduces run 1: PASS
```json
{
 "median_auc": [
  0.5076388051300607,
  0.5076388051300607
 ],
 "n": [
  null,
  419
 ]
}
```

### 2.1 Non-AI generation counts and the 29 failure records reproduce run 1 (D2: preserved): PASS
```json
{
 "made": [
  785,
  785
 ],
 "failed": [
  29,
  29
 ],
 "failure_methods": {
  "copy_move": 29
 },
 "failures_only_now": [],
 "failures_only_run1": [],
 "failure_records_changed": [],
 "N_pixel_md5_differs_vs_run1": 0
}
```

### 2.2 D2 fallback set is separate, traceable and kept out of test evaluation: PASS
```json
{
 "fallback_made": 29,
 "fallback_failed": 0,
 "rows": 29,
 "by_method": {
  "nonai:ns": 9,
  "nonai:telea": 9,
  "nonai:splice": 11
 },
 "by_split": {
  "testing": 10,
  "training": 7,
  "validation": 12
 },
 "untraceable": [],
 "testing_rows_enabled_for_eval": []
}
```

### 2.3 Non-AI edits use the same original + mask as their matched AI edits; quality within run-1 range: PASS
```json
{
 "N_rows": 814,
 "by_method": {
  "nonai:ns": 219,
  "nonai:telea": 206,
  "nonai:copy_move": 165,
  "nonai:splice": 224
 },
 "matched_P_missing": [],
 "orig_or_mask_differs_from_matched_P": [],
 "identical_out_mask": [
  {
   "n": 785,
   "min": 0.5867,
   "p5": 0.9793,
   "median": 0.9984
  },
  {
   "n": 785,
   "min": 0.5867,
   "p5": 0.9793,
   "median": 0.9984
  }
 ],
 "changed_in_mask": [
  {
   "n": 785,
   "min": 0.7304,
   "p5": 0.9391,
   "median": 0.9976
  },
  {
   "n": 785,
   "min": 0.7304,
   "p5": 0.9391,
   "median": 0.9976
  }
 ],
 "below_run1_minimum": [],
 "fallback_set_quality": {
  "identical_out_mask": {
   "n": 29,
   "min": 0.7969,
   "p5": 0.9693,
   "median": 0.9871
  },
  "changed_in_mask": {
   "n": 29,
   "min": 0.7221,
   "p5": 0.7788,
   "median": 0.9974
  },
  "by_method": {
   "nonai:ns": 9,
   "nonai:telea": 9,
   "nonai:splice": 11
  }
 }
}
```

### 2.4 No metadata shortcut between TGIF A / N / P: PASS
```json
{
 "flags": {},
 "max_single_feature_auc": {
  "A_vs_P": 0.5333,
  "N_vs_P": 0.5766,
  "A_vs_N": 0.5401,
  "AN_vs_PF (AI involvement)": 0.5623
 },
 "N_vs_P_pixel_probe_loader_auc": [
  0.5336,
  0.518
 ]
}
```

### 3.1 OpenSDI scan complete and consistent with the packaged index; partial edits stay unverified: PASS
```json
{
 "rows_scanned": 300824,
 "expected": 300824,
 "packaged_index_matches_scan": true,
 "duplicate_keys": 0,
 "partial_edit_type": "mixed: keep edit_kind = unverified_partial (no pixel labels); image-level external test only",
 "pairs_measured": 60,
 "partial_rows_with_pixel_eval": 0
}
```

### 3.2 Class F photo-level isolation and pairing: PASS
```json
{
 "F_rows": 2994,
 "paired_A_rows": 2994,
 "selected_pairs": 3000,
 "candidates_after_holdout": 10563,
 "excluded": {
  "fake_without_real": 2444,
  "real_without_fake": 2444,
  "heldout:opensdi_test_unstructured": 8
 },
 "split_counts": {
  "training": 2123,
  "testing_candidate": 411,
  "validation": 460
 },
 "split_fractions": {
  "training": 0.709,
  "testing_candidate": 0.137,
  "validation": 0.154
 },
 "F_without_same_split_source_A": [],
 "groups_in_multiple_splits": 0,
 "overlap_with_heldout_recomputed": {
  "opensdi_test_entire": 0,
  "opensdi_test_unstructured": 0,
  "tgif_any_split": 0,
  "cocoglide": 0,
  "susy_sample": 0
 }
}
```

### 3.3 F source verification (fake unrelated to its source; source = COCO train2017): PASS
```json
{
 "ncc_fake_vs_source": {
  "n": 2994,
  "missing": 0,
  "max": 0.5885,
  "median": 0.031
 },
 "rejects": {
  "source_relation": 6
 },
 "reject_records": 6,
 "reject_examples": [
  {
   "group_id": "coco:252868",
   "split": "training",
   "stage": "source_relation",
   "reason": "fake correlates with its source photo (NCC 0.6528 >= 0.6)",
   "ncc_fake_vs_source": 0.6528,
   "fake_unrelated_to_source": false
  },
  {
   "group_id": "coco:278858",
   "split": "testing_candidate",
   "stage": "source_relation",
   "reason": "fake correlates with its source photo (NCC 0.6199 >= 0.6)",
   "ncc_fake_vs_source": 0.6199,
   "fake_unrelated_to_source": false
  },
  {
   "group_id": "coco:306947",
   "split": "training",
   "stage": "source_relation",
   "reason": "fake correlates with its source photo (NCC 0.6527 >= 0.6)",
   "ncc_fake_vs_source": 0.6527,
   "fake_unrelated_to_source": false
  },
  {
   "group_id": "coco:307054",
   "split": "training",
   "stage": "source_relation",
   "reason": "fake correlates with its source photo (NCC 0.6161 >= 0.6)",
   "ncc_fake_vs_source": 0.6161,
   "fake_unrelated_to_source": false
  },
  {
   "group_id": "coco:406766",
   "split": "training",
   "stage": "source_relation",
   "reason": "fake correlates with its source photo (NCC 0.6728 >= 0.6)",
   "ncc_fake_vs_source": 0.6728,
   "fake_unrelated_to_source": false
  }
 ],
 "coco_source_check": {
  "checked": 40,
  "identical": 40,
  "unreachable": 0,
  "verified": true
 },
 "coco_differences": []
}
```

### 4.1 F gate: pixel-statistics probe, F vs same-source A, matched preprocessing: FAIL
```json
{
 "probe_auc": {
  "raw": 0.929,
  "loader": 0.8216,
  "canonical": 0.845,
  "matched": 0.8626
 },
 "n": 300,
 "n_groups": 290,
 "notebook_gate": {
  "policy": "matched",
  "auc": 0.8626,
  "status": "FAIL"
 },
 "top_single_features_matched": [
  [
   "hf_ratio",
   0.8696
  ],
  [
   "lap_var_log",
   0.6907
  ],
  [
   "val_std",
   0.6274
  ],
  [
   "sat_mean",
   0.5603
  ]
 ],
 "run1_canonical": "0.78-0.82 (FAIL)"
}
```

### 4.2 Dataset/source-domain cue: OpenSDI images vs TGIF images after matched preprocessing: BLOCKED
```json
{
 "matched_probe_auc": {
  "F_vs_tgif_A_N_P": 0.9155,
  "coco_train_A_vs_tgif_A (source)": 0.7572
 },
 "raw_probe_auc": {
  "F_vs_tgif_A_N_P": 0.981,
  "coco_train_A_vs_tgif_A (source)": 0.9048
 },
 "interpretation": "F vs TGIF classes and OpenSDI-real vs TGIF-real both measure the source domain. If the real-vs-real AUC is as high as F-vs-TGIF, the separation is the source, not AI."
}
```

### 4.3 F metadata (size, format, bytes/pixel) in the stored files: FAIL
```json
{
 "flags": {
  "width": "warn",
  "height": "CRITICAL",
  "n_pixels": "CRITICAL",
  "file_bytes": "CRITICAL",
  "bytes_per_pixel": "CRITICAL",
  "format": "CRITICAL",
  "dataset": "CRITICAL",
  "size_bucket": "CRITICAL"
 },
 "auc": {
  "width": 0.7713,
  "height": 0.9059,
  "n_pixels": 0.9949,
  "aspect": 0.5351,
  "file_bytes": 0.998,
  "bytes_per_pixel": 0.9966,
  "format": 1.0,
  "dataset": 1.0,
  "size_bucket": 0.9792
 },
 "F_formats": {
  "JPEG": 2994
 },
 "F_source_A_formats": {
  "JPEG": 2993,
  "PNG": 1
 },
 "note": "raw files differ by design (OpenSDI JPEG vs TGIF PNG); Phase 3 must apply the matched loader to every class"
}
```

### 5.1 LaMa reference check (Carve/LaMa-ONNX model card output): FAIL
```json
{
 "psnr_db": [
  23.06,
  23.06
 ],
 "diagnosis_best": {
  "resize": "pil_bilinear",
  "channels": "bgr",
  "mask_dilate": 15,
  "scale": 1.0,
  "psnr_all": 35.57,
  "psnr_outside": 43.69,
  "psnr_inside": 25.23
 },
 "top_variants": [
  {
   "resize": "pil_bilinear",
   "channels": "bgr",
   "mask_dilate": 15,
   "scale": 1.0,
   "psnr_all": 35.57,
   "psnr_outside": 43.69,
   "psnr_inside": 25.23
  },
  {
   "resize": "cv2_area",
   "channels": "bgr",
   "mask_dilate": 15,
   "scale": 1.0,
   "psnr_all": 35.35,
   "psnr_outside": 43.85,
   "psnr_inside": 24.94
  },
  {
   "resize": "cv2_linear",
   "channels": "bgr",
   "mask_dilate": 15,
   "scale": 1.0,
   "psnr_all": 35.1,
   "psnr_outside": 43.28,
   "psnr_inside": 24.74
  },
  {
   "resize": "pil_bicubic",
   "channels": "bgr",
   "mask_dilate": 15,
   "scale": 1.0,
   "psnr_all": 34.99,
   "psnr_outside": 44.23,
   "psnr_inside": 24.48
  },
  {
   "resize": "pil_bilinear",
   "channels": "rgb",
   "mask_dilate": 15,
   "scale": 1.0,
   "psnr_all": 34.94,
   "psnr_outside": 43.69,
   "psnr_inside": 24.49
  }
 ],
 "source_sizes": {
  "image": [
   640,
   800
  ],
  "mask": [
   640,
   800
  ],
  "reference": [
   512,
   512
  ]
 }
}
```

### 5.2 LaMa exclusion enforced while the reference check fails; diagnosis preserved: PASS
```json
{
 "diagnosis_file_present": true,
 "lama_rows": 0,
 "accepted_for_evaluation": false,
 "run1_rows_despite_failed_gate": 40
}
```

### 6.1 Labels consistent with edit kind and source; unchanged from run 1; D1 applied: PASS
```json
{
 "rows_checked": 9615,
 "inconsistent": [],
 "n_inconsistent": 0,
 "class_changed_vs_run1": 0,
 "shift_corrected_rows": 52,
 "shift_corrected_pixel_eval_not_false": [],
 "decision_counts": {
  "D1_shift_corrected_pixel_excluded": 52
 }
}
```

### 6.2 All four classes present in training and validation: PASS
```json
{
 "counts": {
  "training": {
   "A": 2309,
   "N": 385,
   "P": 1163,
   "F": 2123
  },
  "validation": {
   "A": 568,
   "N": 204,
   "P": 647,
   "F": 460
  },
  "testing": {
   "A": 94,
   "N": 196,
   "P": 615,
   "F": 0
  },
  "testing_candidate": {
   "A": 411,
   "N": 0,
   "P": 0,
   "F": 411
  }
 },
 "missing": [],
 "run1_class_distribution": {
  "testing|P": 655,
  "testing|A": 94,
  "training|P": 1163,
  "training|A": 186,
  "validation|P": 647,
  "validation|A": 108,
  "testing|N": 196,
  "training|N": 385,
  "validation|N": 204,
  "external_or_candidate|P": 100,
  "external_or_candidate|A": 200,
  "external_or_candidate|F": 100
 },
 "ratios_training": {
  "A": 0.386,
  "N": 0.064,
  "P": 0.194,
  "F": 0.355
 }
}
```

### 6.3 Class F in the frozen test split: BLOCKED
```json
{
 "testing_candidate": {
  "A": 411,
  "N": 0,
  "P": 0,
  "F": 411
 },
 "frozen_test_F": 0,
 "status": "the F testing_candidate part needs your approval before it joins the frozen test split"
}
```

### 7.1 Dataset archives: tar sha256 and every member's sha256 match their manifests: PASS
```json
{
 "fclass": {
  "status": "verified",
  "members": 6000,
  "manifest_files": 6000,
  "n_bad": 0,
  "n_missing": 0,
  "tar_sha256_ok": true
 },
 "reviews": {
  "status": "verified",
  "members": 81,
  "manifest_files": 81,
  "n_bad": 0,
  "n_missing": 0,
  "tar_sha256_ok": true
 },
 "tgif_derived_change": {
  "status": "verified",
  "members": 2454,
  "manifest_files": 2454,
  "n_bad": 0,
  "n_missing": 0,
  "tar_sha256_ok": true
 },
 "tgif_derived_fallback": {
  "status": "verified",
  "members": 29,
  "manifest_files": 29,
  "n_bad": 0,
  "n_missing": 0,
  "tar_sha256_ok": true
 },
 "tgif_derived_nonai": {
  "status": "verified",
  "members": 950,
  "manifest_files": 950,
  "n_bad": 0,
  "n_missing": 0,
  "tar_sha256_ok": true
 },
 "not_downloaded": []
}
```

### 7.2 No missing files: every manifest path is in an archive (derived) or in the raw sha256 list (TGIF): PASS
```json
{
 "missing_by_archive": {},
 "archive_manifest_files": {
  "fclass": 6000,
  "reviews": 81,
  "tgif_derived_change": 2454,
  "tgif_derived_fallback": 29,
  "tgif_derived_nonai": 950
 },
 "raw_tgif_sha256_entries": 34895
}
```

### 7.3 Run state saved: work_state.tar complete, previous state kept, backup index clean: FAIL
```json
{
 "work_state_tar_bytes": 95027200,
 "prev_tar": true,
 "backup_index": {
  "tgif_derived_nonai": {
   "remote": "already up to date",
   "n_files": 950,
   "skipped": null,
   "verified": null
  },
  "tgif_derived_fallback": {
   "remote": "already up to date",
   "n_files": 29,
   "skipped": null,
   "verified": null
  },
  "tgif_derived_lama": {
   "remote": null,
   "n_files": null,
   "skipped": "empty",
   "verified": null
  },
  "tgif_derived_change": {
   "remote": null,
   "n_files": 2454,
   "skipped": null,
   "verified": null
  },
  "fclass": {
   "remote": "already up to date",
   "n_files": 6000,
   "skipped": null,
   "verified": null
  },
  "reviews": {
   "remote": null,
   "n_files": 81,
   "skipped": null,
   "verified": null
  }
 },
 "entries_not_verified": [],
 "store": "local directory",
 "missing_from_work_state_tar": [
  "reports/phase2_colab_pilot_report.json",
  "manifests/phase2_colab_pilot_manifest.jsonl",
  "manifests/nonai_failures.jsonl",
  "manifests/nonai_fallback_set.jsonl",
  "manifests/fclass_rejects.jsonl"
 ]
}
```

### 8.1 R1: persistent, reproducible rerun with corrected reports: FAIL
```json
{
 "depends_on": "0.1 1.1 1.2 1.3 1.4 2.1 2.2 2.3 7.1 7.2 7.3"
}
```

### 8.2 R2: LaMa >= 30 dB, or LaMa dropped from the external tests: BLOCKED
```json
{
 "reference": "FAIL",
 "exclusion_enforced": "PASS",
 "decision_needed": "fix the I/O convention (see diagnosis) or drop LaMa"
}
```

### 8.3 R3: class F built, verified and through the shortcut gate: FAIL
```json
{
 "parts": {
  "3.2": "PASS",
  "3.3": "PASS",
  "4.1": "FAIL"
 }
}
```

### 8.4 Phase 2 ready for Phase 3 (R1-R3); R4 (scale) and R5 (evaluation protocol) still needed before training: FAIL
```json
{
 "R4": "your choice of tier T1/T2/T3 and D5",
 "R5": "evaluation protocol in writing"
}
```
