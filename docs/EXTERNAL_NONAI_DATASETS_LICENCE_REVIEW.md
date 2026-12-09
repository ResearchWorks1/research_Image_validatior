# External non-AI manipulation datasets: licence and suitability review (D8)

**Status:** desk review of public documentation, 2026-12-01. **Nothing was downloaded.** CASIA and IMD2020 stay unused.

**Pages read:**
* https://staff.utia.cas.cz/novozada/db (IMD2020)
* https://github.com/namtpham/casia2groundtruth (CASIA v2 masks)
* http://forensics.idealtest.org/ (the original CASIA distributor): **unreachable** (DNS failure)
* the TGIF page (for comparison): https://github.com/IDLabMedia/tgif-dataset

**Reading guide:**
* **Verified** = stated on a page that was read.
* **Unresolved** = not stated, or the page was not reachable.

## 1. IMD2020 (Novozamsky, Mahdian, Saic; WACV 2020)

| | Verified | Unresolved |
|---|---|---|
| Licence | — | **no licence stated** on the download page. It says only: "Both datasets are publicly available to support research on image manipulation detection and localization" |
| Access | direct zip downloads; no registration stated | archive sizes (not captured) |
| Citation | "If you use these datasets, please cite the following papers": WACV 2020 and IET Biometrics 2021 | — |
| Composition | 2,010 real-life manipulated images with originals and binary masks; 35,000 real images from 2,322 camera models; **35,000 inpainting images made with Yu et al. 2018** (arXiv:1801.07892); 2,759 PRNU images from 32 cameras | the editing tools used for the 2,010 real-life images |

**Suitability for the non-AI manipulation indicator:**
* **Real-life set (2,010):** potentially useful as a real-world, **non-AI** external test, provided the editing tools are non-generative. **Unresolved:** the paper or page would need to confirm that no learned or generative tools were used.
* **The 35,000-image inpainting set is NOT non-AI.** Yu et al. 2018 is a learned (deep generative) inpainting method. Under ADR-2 and the partial-edit plan v3, learned inpainting counts as **AI** (the same rule as LaMa). It could serve only as an external *AI-edit* test, after a licence check.
* **Real camera images (35,000):** a possible source of extra authentic images (camera diversity), subject to the licence.
* **Required before any use:** written licence or terms from the authors (contact listed on the page); confirmation of the tools used in the real-life set; a COCO and source-photo overlap check (not applicable if the images are not COCO).

## 2. CASIA v2.0 (Dong, Wang, Tan; ChinaSIP 2013)

| | Verified | Unresolved |
|---|---|---|
| Licence | — | **no licence stated** on the ground-truth repository (no LICENSE file). The original distributor's site is **unreachable**, so the dataset's terms could not be checked. The partial-edit plan records the licence as "other" (from an earlier source) |
| Access | ground-truth masks downloadable from the repository. The repository author removed the original-dataset link ("to avoid the confusion"); a Google Drive copy (about 2.6 GB) and a "Revised dataset" link are mentioned | whether the mirrors are authorised by the original distributor |
| Citation | cite Dong et al. 2013 and Pham et al. 2019 (*Symmetry*) | — |
| Composition | originally 5,123 tampered images (3,274 copy-move, 1,849 spliced). After renaming: 3,295 copy-move and 1,828 spliced | the authentic image count (not stated on the page read) |

**Suitability:**
* **Content.** Copy-move and splicing from 2013 predate generative inpainting, so they are plausibly **non-AI**. That fits the manipulation indicator and the "non-AI edits must not be called AI" metric.
* **Known issues:**
  * the partial-edit plan notes known file-naming errors;
  * an index notes the corrected masks still have issues;
  * CASIA has documented compression and size biases between authentic and tampered images in the literature. **Unresolved here** (not verified in this review): this is a shortcut risk that would need a check.
* **Required before any use:** confirm the licence with the Institute of Automation, CAS (the original site is unreachable); use only an authorised copy; mask quality check; shortcut (format/size) check per `ai_detection_module/data/shortcuts.py`.

## 3. Comparison with TGIF (context)

TGIF has a verified licence: CC BY-SA 4.0, per the repository README and `LICENSE.txt`. Neither CASIA nor IMD2020 has a licence verified on its current public pages.

## 4. Recommendation (no action taken)

1. **Neither dataset is cleared for use.** Both need licence confirmation from their authors or distributors.
2. **If cleared:**
   * use only as **external held-out tests**, never for training or threshold selection;
   * IMD2020 real-life (non-AI, if tools are confirmed) and CASIA v2 (non-AI) go to the manipulation axis;
   * IMD2020 inpainting goes to the **AI** axis, as a learned-inpainting test.
3. **Report as a limitation until then:** the non-AI hard negatives are self-generated classical edits on TGIF training originals (R6 in the governance review).
