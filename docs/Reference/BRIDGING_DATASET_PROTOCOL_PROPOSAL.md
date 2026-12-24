# Bridging dataset: proposed generation and evaluation protocol (D10)

**Status:** **PROPOSAL ONLY.**
* No image is generated, downloaded or modified.
* It needs separate approval of the protocol, of generation compute (GPU; note the standing "no Colab" constraint), of downloads and of every fitting step.
* No F1, F2 or F3 record, gate or approval is affected.
* CP2, Phase 3 and the 0.65 gate are unchanged.

## 1. Why

In the current data, class and source are aligned:
* partial AI edits exist only in TGIF (COCO val2017, TGIF processing);
* fully-AI images exist only in F2 (COCO train2017, our processing);
* authentic photos of the two sources are distinguishable (matched probe AUC 0.76; TGIF's processing chain could not be identified).

So cross-source evaluation, fully-vs-partial in particular, cannot separate class evidence from source evidence. The bridging dataset puts **every class in every source**.

## 2. Design: classes × sources × methods (a crossed design)

| | Source S_A: TGIF-domain photos | Source S_B: F2-domain photos | Source S_C: fresh photos (new, never used) |
|---|---|---|---|
| **Authentic** | TGIF originals (training split only) | COCO train2017 photos not used by F2 | new photos (Tier-B-like; licensed; camera diversity) |
| **Fully AI-generated** | generations from the same captions | generations (as F2) | generations |
| **Partially AI (spliced)** | TGIF sd2-sp (training) + our own inpainting with the same tools as the other columns | our inpainting on S_B photos | our inpainting on S_C photos |
| **Partially AI (full regeneration)** | TGIF sd2-fr (training) + ours | ours | ours |
| **Non-AI manipulated** | classical edits (Telea, NS, copy-move, splice) | the same methods | the same methods |

**Methods** (every method is applied in every source):
* **Fully-AI generators:** at least 2 for development, plus at least 1 held-out generator (for example, the F2 set plus FLUX, which is held out).
* **AI editors:** at least 2 for development (for example, a diffusion inpainter in both spliced and full-regeneration mode), plus held-out editors (for example, an SDXL-based inpainter and a learned non-diffusion inpainter such as LaMa).
* **Masks:** the same mask families and area bins in every source. For S_B and S_C, use object masks from COCO annotations or a segmenter, plus random rectangles.

**Harmonisation.** Every image of every class and source goes through the **same** post-processing (resolution policy, encoding, views) before any feature is computed.

## 3. Leakage prevention and grouped splits

1. **Source-photo identity.**
   * Every derived image (generation, edits, re-encodes) carries its source-photo id.
   * All images of one source photo stay in **one** split.
   * TGIF's category reuse is handled by grouping on COCO id.
2. **Isolation from every existing reserved or protected set**, checked by aggregate count only:
   * the 230 F2 photos (including the 28 reserved test candidates and validation): **0 overlap required**;
   * TGIF testing, validation and the E-quarantine categories;
   * OpenSDI test sets, CocoGlide, SuSy;
   * `frozen_test_split.json`: checked only via a custodian procedure (B7 pattern).
3. **Near-duplicate checks:** perceptual hash and exact pixel duplicates, across and within splits.
4. **Shortcut gates per class pair *within* each source** (as the existing F gate, `ai_detection_module/data/shortcuts.py`): metadata, size, format and encoding identity, plus a matched low-level probe.
5. **Source probe.** Authentic-only source separability is measured and reported. Harmonisation should reduce it; it cannot be required to vanish.
6. **Generation provenance.** Generator, version or commit, seed, parameters and prompt are recorded per image; source sha256 is recorded.

## 4. Splits and evaluation

| Split | Composition | Use |
|---|---|---|
| Development (training + grouped validation folds) | S_A and S_B, development generators and editors | training, model selection, calibration, threshold selection |
| **Source-held-out test** | all of S_C (never seen in development) | primary cross-source evaluation |
| Method-held-out test | held-out generator and editors, in all sources | unseen-method generalisation |
| **Independent held-out set** | a separate S_C partition, built and **frozen with hashes before development begins**, held by a data custodian, used **once** | confirmatory evaluation |

**Source-balanced evaluation:**
* Every reported comparison uses equal numbers of authentic images per source.
* Metrics are reported **per source** and as the source-balanced mean (never a pooled headline dominated by one source).
* For fully vs partial: the confusion matrix per source.
* For the authentic false-positive rate: per source.

**Metrics** are those of the governance review §5–§6:
* TPR at the FPR limits;
* localisation F1 / IoU;
* non-AI edits called AI;
* coverage and selective risk;
* per-condition calibration.

## 5. Sample size

* Derived from the research team's targets (`docs/OPERATING_POINT_DECISIONS_FOR_RESEARCH_TEAM.md` §3).
* **Example:** a source-held-out authentic-FPR claim at L = 0.05 (95%, 0 errors) needs at least 59 authentic source photos in S_C's test partition, per condition if per-condition limits are chosen.
* The same holds per class and per editor reported.
* Effective n is the number of source photos.

## 6. Dependencies and approvals required

| Item | Status |
|---|---|
| Protocol approval | needed |
| Photo sources and licences (COCO CC BY 4.0; TGIF CC BY-SA 4.0; new photos: rights to be secured) | to verify |
| Generator and editor licences (SDXL, SD3.5, PixArt, FLUX, LaMa: each model's licence) | **to verify; not checked in this proposal** |
| Compute for generation (GPU) | needs approval; conflicts with the standing "no Colab" constraint unless another GPU route is approved |
| Relation to S1 (smoothness-matched pilot, postponed until after F3) | to be decided: S1's matching rules could be built into S_B / S_C generation |
| Custodian procedure for the independent held-out set | as for B7 |
| Effect on F3 | none: no F3 input, gate or protected set is touched |
