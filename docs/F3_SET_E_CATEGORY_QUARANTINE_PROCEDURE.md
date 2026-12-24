# Set-E category quarantine: procedure for the authorised F3 governance owner (D5′)

**Status:** procedure only. **Not performed.** Claude has not inspected, and must not inspect, any E-stage selection settings, the set-E record, its outputs or `frozen_test_split.json`.

## 1. Purpose

Set E consists of up to 40 TGIF sd2-sp and 40 sd2-fr images from the **TGIF training split**. It was used as exploratory second looks in R3-D9, F1 and F2, and is guarded by F3 as a protected set until F3's freeze.

The local branch will use TGIF training data. Every image that **could** belong to E must be excluded from local-branch training, validation and testing, without revealing which images are in E.

**Method:** exclude at **category level**, as a superset of E. Only (variant, category) pairs are communicated.

## 2. Who

* **Allowed:** one authorised person responsible for F3 governance (the "governance owner").
* **Not allowed to see anything beyond the final category list:** Claude, other AI assistants, unauthorised researchers.

## 3. What the governance owner may and may not read

| May read | Must not read |
|---|---|
| The E-stage **selection settings** in the frozen stage code or configuration: which TGIF archives (variant, split) the E stage streams, and how it chooses categories (for example, a fixed category list or "the first N categories of the archive") | the set-E record (selected image ids), E feature files, E scores or results, F2 `E_results`, any per-image E output; `frozen_test_split.json`; TGIF testing data |

## 4. Steps

1. Locate the E-stage selection settings for each frozen package that ran an E stage (R3-D9, AAWF-F1, AAWF-F2).
2. For each package, determine the set Q of (variant, category) pairs from which E images **could** have been drawn.
   * **If the settings name categories explicitly:** Q = those pairs.
   * **If the settings select by position** (for example, "first N categories in archive order") and the order is fixed: Q = the first N categories of each named archive. Archive order can be verified from the TGIF archive member listing, which is public metadata.
   * **If the scope depends on run-time behaviour** that cannot be read from the settings alone (for example, "stream until 40 eligible images are found"): take a **conservative superset**, i.e. every category the stream could have reached under the settings. If even that cannot be bounded without reading E outputs, **stop (§6)**.
3. Take the union of Q over all packages and both variants. **Recommended:** extend each category to *every* variant and to the matching originals and derived edits (orig, sd2-sp, sd2-fr, non-AI derivatives), so that whole source photos are quarantined.
4. Fill in the record (§5) and deliver it. Nothing else is communicated.

## 5. Quarantine record (the only output)

```json
{
  "record_type": "AAWF set-E category quarantine (TGIF training split)",
  "date": "YYYY-MM-DD",
  "governance_role": "<authorised role>",
  "basis": "E-stage selection settings of the frozen packages only; no E record or output read",
  "packages_examined": ["R3-D9", "AAWF-F1", "AAWF-F2"],
  "quarantined_categories": ["<category>", "..."],
  "applies_to": "all TGIF training-split files of these categories: orig, masks, sd2-sp, sd2-fr, and derived non-AI edits",
  "superset": true,
  "no_protected_disclosure_confirmed": true
}
```

The record contains **category names only**: no image ids, counts of E members, scores or file names.

## 6. Stop conditions (report the blocker; do not work around it)

* The category scope cannot be bounded from the selection settings without reading E outputs or the E record.
* The governance owner role is not assigned or not available.
* The settings imply that E could come from *any* training category. Quarantine would then remove all TGIF training data, and the local-branch data plan must be revised (for example, the bridging dataset, D10).

## 7. Known, non-protected context (for scoping only)

* **Frozen configuration text:** E = "TGIF SD2 sd2-sp/sd2-fr training split, ≤ 40 photos each" (`experiments/r3d9/aawf_r3d9/resources/config.json`, `experiments/aawf_f1/aawf_f1/resources/config.json`).
* **A non-protected report** (`results/reports/AAWF_F2_R3D10B_DELIVERY_REPORT.md` §1) states that the F2 TGIF stage streamed the orig training archive "to reach the `bottle` and `toaster` categories".
* **The local Phase 2 pilot** fetched only the **first category** of each training archive (`data/tgif/_fetchlog/`):
  * sd2-sp: toaster, then bottle;
  * sd2-fr: cat, then handbag.

  If the E stage also took the first categories, **all locally available partial-edit data may lie inside Q**. This is a hypothesis to be settled only by the governance owner.
