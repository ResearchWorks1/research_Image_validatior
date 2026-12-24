# Proposal: TGIF training-split download for the local branch (D6)

**Status:** **PROPOSAL ONLY. Deferred by your decision. Nothing has been downloaded.** It needs separate approval, and it depends on the set-E quarantine result (D5′).

## 1. Source and licence (verified from public documentation, 2026-12-01)

| Item | Verified fact | Source |
|---|---|---|
| Dataset | TGIF: Text-Guided Inpainting Forgery Dataset (IDLab, Ghent University – imec) | https://github.com/IDLabMedia/tgif-dataset |
| Licence | "We distribute this dataset under the CC BY-SA 4.0 license." The repository's `LICENSE.txt` is "Attribution-ShareAlike 4.0 International" | the repository README and `LICENSE.txt` |
| Source photos | MS-COCO, "with a CC BY 4.0 license" | the repository README |
| Access | direct download links (imec cloud share), no registration stated | the repository README |
| Citation | BibTeX for TGIF (mareen2024tgif) given in the repository | the repository README |
| Size table | authentic 3,124 (train 2,440 / val 341 / test 343); TGIF manipulated 74,976 | the repository README |

**Licence obligations to honour:**
* **Attribution:** cite TGIF and COCO.
* **ShareAlike:** any *redistributed* derived dataset (for example, our non-AI edits or crops) must carry CC BY-SA 4.0.
* The licence permits research use.
* **Not verified:** the terms of the generator models used inside TGIF (SD2, SDXL, Adobe Firefly). They matter only for redistribution, and SDXL and Firefly are not downloaded anyway.

## 2. Permitted split and file categories

**Download only the training split.**

| Archive (training) | Size (`reports/tgif_sizes.json`) | Download? | Reason |
|---|---|---|---|
| `orig_training` | 5.653 GB | **yes** | authentic originals (matched to edits by size: hazard 2 of the plan) |
| `masks_training` | 0.032 GB | already local (24,400 files, all 53 categories) | — |
| `sd2-sp_training` | 14.36 GB | **yes** | spliced AI edits: the critical missing class |
| `sd2-fr_training` | 5.907 GB | **yes** | full-regeneration AI edits, reported separately |
| `ps-sp_training` | 13.949 GB | **no** | reserved unseen-editor test (Adobe Firefly) |
| `sdxl-fr_training` | 14.542 GB | **no** | reserved unseen-editor test |
| any `validation` or `testing` archive | — | **no** | D3 pending; "TGIF testing" restriction |

**Total streamed:** about 25.9 GB.

**Categories:** all 53 training categories **minus the quarantine set Q** from the governance owner (D5′). Without Q, the download cannot proceed.

## 3. Expected counts (estimates, to be verified against the archive listing at download time)

**Derivation.** Local training-split folders give constant per-entry ratios: 10 masks, 3 originals (three sizes), 6 sd2-fr and 6 sd2-sp files (3 variations × 2 mask types) per (category, photo) entry. 24,400 training masks ÷ 10 = **2,440 entries**, matching TGIF's 2,440 training authentic images. These entries cover **1,558 distinct COCO photos**, because one photo is reused for up to 7 categories.

| Before quarantine | Entries | Original files | sd2-sp files | sd2-fr files |
|---|---|---|---|---|
| All 53 categories | 2,440 | ≈ 7,320 | ≈ 14,640 | ≈ 14,640 |
| Per category | masks ÷ 10 (for example cat 50, toaster 2, toothbrush 17) | 3 × entries | 6 × entries | 6 × entries |

**After quarantine:** subtract the entries of the categories in Q. **Effective sample size** is the number of distinct COCO photos after quarantine and grouping, not the number of files or patches.

## 4. Intended use (under ADR-1 / ADR-2; each step separately approved)

* **Purpose:** local-branch development (plan M3 baseline, then M4).
* **Classes:** authentic (orig), partially AI-modified (sd2-sp, sd2-fr; reported separately), non-AI manipulated (our derived classical edits from training originals).
* **Splits:** grouped by **COCO id** into training and validation folds **inside** the training split. No TGIF validation (D3), no testing.
* **Not used for:** global-branch training or evaluation; any F3 purpose; any confirmatory claim.

## 5. Conditions and safeguards

1. **Prerequisites:** quarantine record Q delivered (D5′); your approval of this download.
2. **Category filter:** download with the existing category-filtered streaming (`ai_detection_module/data/tgif_fetch.py`: category filter, safe paths, fetch logs). Only non-quarantined categories are written to disk.
3. **Location:** laptop (standing "no Colab" constraint). About 26 GB streamed; the kept files are fewer. Check free disk space first (about 55 GB free at P5).
4. **Integrity:** sha256 of every kept file in a manifest; the fetch log stored; the protected-artefact snapshot and the integrity checker run before and after.
5. **Isolation re-check:** COCO ids of the downloaded set vs all F2 photos. The recorded run-3 result is already 0 overlap with TGIF in any split (`f2_leakage.json`). Re-run on the new manifest; aggregate output only.
6. **Excluded:** `data/external/tgif_sample/` (D9); `data/tgif/*/testing` (untouched).
