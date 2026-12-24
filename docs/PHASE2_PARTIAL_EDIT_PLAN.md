# Phase 2: partial AI-edit detection. Research and implementation plan (v3, 2026-11-19)

Status: **M1-M3 data infrastructure implemented and piloted on real data (see §10 and
`reports/PHASE2_M1_PILOT_REPORT.md`). No Phase-2 model has been trained.** Supersedes v1/v2.

**v3 changes:** (1) the TGIF "name-collision hazard" was an artefact of my own inspection script and
is withdrawn, together with the 987-id restriction; (2) DEFACTO is excluded (licence unknown);
(3) LaMa is defined as a separate learned-inpainting test category; (4) OpenSDI train is verified;
(5) the regenerated-pair validation rule was revised; (6) non-AI edits are one per (original, mask, size). Background: CIFAKE v1 is kept as a **baseline only** (external FPR 93.7 %,
`results/reports/VERIFICATION_cifake_v1.md`). It is never used as an AI decision-maker.

---------------------------------------------------------------------------------------------------
## 0. Research question and non-negotiable rules
Distinguish four image-level classes, and localise and attribute the edited regions:

| Image class | Meaning | Pixel classes present |
|---|---|---|
| **A** authentic | camera image, possibly benignly re-encoded or resized | 0 |
| **N** non-AI manipulated | copy-move, splice from a real photo, classical (non-learned) inpainting | 0 + 1 |
| **P** partially AI-modified | generative inpainting, either spliced (only the region changed) or fully regenerated (the whole image passed through the generator) | 0 + 2 (spliced) / 3 + 2 (regenerated) |
| **F** fully AI-generated | no camera source | 2 |

Pixel classes (`ai_detection_module/labels.py`): **0 authentic, 1 non-AI edit, 2 AI-generated,
3 AI-regenerated, 255 ignore.**

Rules (enforced in code and in the evaluation protocol):
1. **Manipulation ≠ AI.** A changed region is attributed to AI only by a model trained to separate
   class 1 from classes 2/3. A reference change map alone never implies AI.
2. **Genuine edits only.** AI classes come only from real generative pipelines (TGIF, OpenSDI,
   CocoGlide, SID-Set). Non-AI classes come from genuine non-generative operations. No pasted
   synthetic patches stand in for AI edits.
3. **Not every changed pixel is AI-generated.** Regenerated context (class 3) and non-AI edits
   (class 1) are separate labels. Edge and blend pixels are ignored.
4. The edit kind comes **from dataset metadata**, never inferred from pixels.
5. **LaMa mapping (v3):** LaMa synthesises content with a learned generative network, so a LaMa
   edit is image class **P** with pixel class **2** inside the mask. Its inference composites into
   the mask only (verified in its code), so it is `edit_kind = ai_spliced`. It is tagged
   `edit_family = learned_inpainting`, never used in training, and **always reported as its own
   row**, never pooled with diffusion inpainting.
6. Model selection and thresholds use validation data only. Each test set is run once with a
   pre-registered primary setting. External sets are never used for any choice.

---------------------------------------------------------------------------------------------------
## 1. Data verification (done, 2026-11-19)
Evidence files: `reports/tgif_inspection.json`, `reports/tgif_sizes.json`,
`reports/coco_id_sets.json`, `tools/tgif_inspect.py`.

### 1.1 TGIF (primary training and in-distribution test)
| Item | Verified result |
|---|---|
| Availability | Anonymous download from the imec share works; each folder/split is a `.tar.gz` |
| Licence | CC BY-SA 4.0 (dataset); originals MS-COCO, CC BY 4.0 |
| Size | **70.2 GB** total: training 54.4, validation 8.1, test 7.7 (`orig` 7.3, `masks` 0.04, `sd2-sp` 18.6, `ps-sp` 18.0, `sd2-fr` 7.7, `sdxl-fr` 18.6) |
| Edit types | `sd2-sp`, `ps-sp` (Adobe Firefly, spliced by Photoshop), `sd2-fr`, `sdxl-fr`; mask types `segm` + `bbox`; 3 variations each. TGIF2 adds FLUX.1 (schnell/dev/fill) and random-rectangle masks |
| Official splits | **Disjoint by COCO id**: 1,558 / 341 / 343 distinct ids (train/val/test), zero overlap |
| Mask polarity | White = edited. Plain masks are binary; Photoshop masks have feathered borders (7-232 grey levels) |
| Spliced alignment | Median 99.1 % (SD2) / 99.8 % (PS) of out-of-mask pixels identical to the original; difference-to-mask pixel AUC 0.999 / 1.000 |
| Regenerated alignment | Out-of-mask pixels changed (>2 levels): **79 % SD2-fr, 99.6 % SDXL-fr** (median diff 6.3 / 25.5 levels); diff-to-mask AUC 0.84 |
| Format / size | Everything PNG. SD2-fr 512x512; other variants ~1024 px on the long side; originals in 3 sizes (`_orig`, `_orig_1024`, `_orig_512`) |
| ~~Hazard 1: name collisions~~ (withdrawn in v3) | 2,440 training entries map to 1,558 COCO images (one photo reused for up to 7 object categories). Files are stored as `<split>/<category>/<file>`, so **full paths are unique**. The earlier "5,710 collisions" came from my script flattening paths. The loader keys on (split, category, file) |
| Hazard 2: pairing by size | Edited files must be paired with the original and mask of the **same pixel size** (e.g. PS output 683x1024 ↔ `_orig.png`, not `_orig_1024.png`) |

### 1.2 Non-AI manipulation datasets (ground-truth masks)
| Dataset | Verified | Use | Caveats |
|---|---|---|---|
| **Self-generated, matched** (on TGIF originals with TGIF's own masks) | n/a (we create it) | **Main training source for class N** | Mask, location, object and source image are identical to class P, so the only difference is the fill mechanism. Removes the mask-shape and semantics shortcuts |
| **DEFACTO**: **EXCLUDED (v3)** | Kaggle reachable, but licence **"Unknown"** on Kaggle and none on the site or in the paper | Would be a non-AI external test; object removal is classical exemplar-based inpainting (Daisy et al., ICIP 2014, per the paper) | Re-admit only with written permission from the authors (defacto.dataset@gmail.com) |
| **CASIA v2** + masks (namtpham/casia2groundtruth) | masks repo exists | External test (copy-move / splice) | Known file-naming errors; licence "other"; from 2013, so it predates generative inpainting |
| **COVERAGE** (wenbihan/coverage) | repo exists | External test, copy-move with similar-but-genuine objects (hard negatives) | 100 images |
| IMD2020 (real-life subset, ~2k, manual masks) | not yet verified | Real-world non-AI test | Licence and download to verify |
| Korus realistic tampering | not yet verified | Small external test | Mask availability unconfirmed |

Pre-2021 manipulation datasets are useful precisely because they **cannot contain diffusion
edits**. Photoshop "content-aware fill" of that era is PatchMatch, which is classical (class N).

### 1.3 AI external / unseen-generator test sets
| Dataset | Verified | Content | Leakage findings |
|---|---|---|---|
| **CocoGlide** (HF `nebula/CocoGlide`, 123 MB; also grip.unina.it zip) | yes, masks present | 512 GLIDE inpaints + 512 real, 256x256, COCO **val2017** | **280/512 ids overlap TGIF** (193 train, 49 val, 38 test) → exclude the 193 from **our training** |
| **OpenSDI test** (HF `nebula/OpenSDI_test`, 18.3 GB, CC BY-SA 4.0) | yes, masks on `partial/fake` | 5 generators (SD1.5, SD2, SDXL, SD3, FLUX) × 20k: `entire` (full generation, COCO-named reals) + `partial` (inpainted, Megalith reals); **all JPEG** | `entire` reals are COCO-named → id-check needed (pending; the API rate-limited the scan) |
| **SID-Set** (HF `saberzl/SID_Set`, CC BY 4.0, 140 GB) | yes; label 0 real / 1 fully synthetic / 2 tampered; masks for tampered | train 210k + val 30k public; **test 60k via authors only** | Reals from OpenImages; use **val** as external test (never trained on) |
| **SuSy** (already sampled) | yes | Fully AI generated (class F) + COCO reals | **150/300 sampled COCO reals are TGIF originals** → filter by id |
| GIM | **not verified** (no download link found) | 1M SD/GLIDE/DDNM manipulations | Deprioritised until availability is confirmed |
| **OpenSDI train** (HF `nebula/OpenSDI_train`) | **verified v3**: public, CC BY-SA 4.0, 34.8 GB, 200,824 rows, labels real/fake, SD1.5 only, `entire`/`partial` keys, JPEG | Candidate class-F training source (+ A and P from the same source) | COCO-id overlap and the partial edit type (spliced or regenerated) **not yet measured** |
| **LaMa** (big-lama, Apache-2.0, 381 MB) | **verified v3** | Learned (non-diffusion) inpainting, generated by us on TGIF **test** originals with TGIF masks | External test only (see §0 mapping) |
| TGIF2 FLUX / random masks | share reachable | FLUX inpainting; random rectangles | Same COCO ids as TGIF; keep the official splits |

---------------------------------------------------------------------------------------------------
## 2. Labelling fix (done)
`ai_detection_module/labels.py` + `patch_classifier.patch_labels_from_mask(..., edit_kind=...)`.

* The v1 helper labelled all out-of-mask patches authentic. On real TGIF samples that made
  **91.7 % (SD2-fr) and 99.9 % (SDXL-fr) of "authentic" pixels actually changed**. With the v2 map
  those pixels are class 3, and "authentic" pixels in spliced images are 0.00-0.01 % changed.
* `edit_kind` is required (`authentic`, `non_ai`, `ai_spliced`, `ai_regenerated`, `fully_ai`).
* Boundary band (±4 px) and feathered mask values are set to ignore (about 1.5 % of pixels).
* Patches get class fractions (for soft targets) plus a hard label. AI content takes precedence
  over non-AI, and a patch with any edited share below the threshold is skipped.
* `PatchAIClassifier` records the `label_scheme`. Its AI probability is P(class 2) + P(class 3),
  never P(any manipulation).
* Self-test section [6] covers all edit kinds and rejects the old silent assumption.

---------------------------------------------------------------------------------------------------
## 3. Architecture: full-resolution patch attribution model
Design principle from CIFAKE: **never shrink the whole image**. Work on native-resolution tiles,
combine *what the content looks like* (semantic/texture features) with *how the pixels were made*
(residual and noise traces), and keep three separate outputs: manipulation, AI involvement and attribution.

```
image (native res) ──tile 224 px, stride 112──┬─► [S] frozen DINOv2-S/14 tokens (layers 6 + 12) ─┐
                                               ├─► [R] residual stream: fixed SRM high-pass bank   ├─► per-cell features
                                               │       + small CNN (stride 14)                     │   (14 px grid)
                                               └─► [C] self-similarity: max cosine of each token  ─┘
                                                       to non-neighbouring tokens (copy-move cue)
per-cell features ──► 1x1 fusion ──► dilated 3x3 context block ──► 4-class cell logits {0,1,2,3}
        │                                                              └─► upsample ×14 → pixel maps
        └─► attention-MIL pooling + global stats ──► image head {A, N, P, F} (+ "uncertain" band)
optional reference (AAWF registered original) ──► align + change map ──► region attribution
```

Why each part:
* **[S] DINOv2 (frozen):** general-purpose features. Intermediate layers keep texture detail.
  Frozen weights mean small trainable parameter counts, lower overfitting risk on ~1-2k source
  images, and the T4 handles it. CLIP ViT-B/16 dense tokens are an ablation.
* **[R] residual stream:** diffusion VAE decoders, classical PDE/exemplar inpainting and
  copy-move leave different **low-level** traces: decoder spectral patterns vs. over-smooth fills
  vs. preserved camera noise in duplicated content. SRM filters fixed, CNN trained from scratch,
  under 1 M parameters.
* **[C] self-similarity:** copy-move duplicates content inside the image. A non-local similarity
  peak is evidence for class N, not for AI, and it helps separate the two.
* **Context head:** an inpainted region is defined by its contrast with its surroundings, so the
  receptive field is about 10 cells (140 px).
* **Image head:** MIL pooling, so a small edited region can drive the image label; class F needs
  most cells to be AI.
* **Reference-aware module (AAWF mode):** with the registered original, the change map gives
  *where* things changed. The cell classifier gives *what kind* of change (classes 1 vs 2), and
  a widespread small difference outside the edit indicates regeneration (class 3). Measured
  out-of-mask differences of 6-25 levels make this detectable. A change alone is never called AI.

Training: soft-target cross-entropy per cell (targets = class fractions, ignore excluded,
class-balanced) + image-level cross-entropy + a consistency term. Backbone frozen; about 2-5 M
trainable parameters; AdamW; AMP fp16; augmentation applied **before** feature extraction (see §6),
so features are computed on the fly, not cached. Temperature scaling on val. Thresholds on val at
**5 % and 1 % authentic→AI FPR**.

Baseline ladder (each step must beat the previous one on val, otherwise drop the component):
B0 the existing forensic patch features + random forest (CPU) → B1 DINOv2 + linear per cell →
B2 + residual stream → B3 + self-similarity + context head (full model). TruFor (pretrained) is
evaluated as an external localisation reference only, after checking its licence.

### AAWF compatibility (output schema 0.3, interface only; no fusion in this phase)
Separate calibrated evidence channels, so the future adaptive weighted fusion can weight them by
reliability:
`p_class {A, N, P, F}`, `manipulation_score` = 1 - P(A), `ai_involvement_score` = P(P) + P(F),
`ai_edit_attribution` (region-level P(AI | edited region), with `attribution_basis` =
`blind_cells` or `reference_change+cells`), `localization` (mask path, area, regions),
`reliability` (input resolution, estimated JPEG quality, degradation flags, OOD distance of the
DINOv2 features to training, calibration version) and `attack_type_hint` ∈ {none,
non_ai_manipulation, generative_inpainting, full_generation, uncertain}.

---------------------------------------------------------------------------------------------------
## 4. Training data composition (seen-generator protocol)
Source images: all TGIF train originals (2,440 category entries / 1,558 COCO photos; v3 withdraws
the 987-id restriction). SD2 training edits: 2,440 × 12 = 29,280 (6 sd2-sp + 6 sd2-fr per entry);
one variation per (original, mask) is sampled per epoch. Multi-object ids are added only after evidence-based pairing
(diff↔mask AUC check) succeeds. The **193 CocoGlide ids are removed**.

| Class | Training source | Notes |
|---|---|---|
| A | TGIF originals (3 sizes) + benignly re-encoded/resized copies | Teaches that JPEG/resize is not manipulation |
| N | **Matched non-AI edits** (v3: one per original + mask + size, ≈ 9.8k for SD2) on the same originals with the same TGIF masks: OpenCV Telea, Navier-Stokes (implemented); `xphoto` shift-map (optional, needs `opencv-contrib-python`), copy-move (region from elsewhere in the same image), splice (region from another *same-split* real photo); feathered with the PS-style border like TGIF-sp | Generated on Colab/CPU; same PNG pipeline as class P |
| P | TGIF **SD2-sp + SD2-fr** | Seen generator family = SD2 |
| F | OpenSDI **train** SD1.5 `entire` fakes (licence CC BY-SA 4.0); COCO-id filtered | Content-matched to COCO. `nebula/OpenSDI_train` is known only from search results; **verify in M1**. Fallback: SID-Set train fully synthetic |

Held out entirely for unseen tests: SDXL-fr, PS-sp (Firefly), FLUX (TGIF2), GLIDE (CocoGlide),
OpenSDI `partial` SDXL/SD3/FLUX, SID-Set tampered, and the DEFACTO / CASIA / COVERAGE non-AI
methods. Learned-but-non-diffusion inpainting (e.g. LaMa) counts as **AI** but is reserved as a
separate unseen test in M5 (optional).

---------------------------------------------------------------------------------------------------
## 5. Evaluation metrics (three separate families + calibration)
All reported with **cluster-bootstrap 95 % CIs by source image** (all variants of one original form one cluster).

**(a) Image classification**
4-class macro-F1, balanced accuracy, per-class precision/recall, confusion matrix. One-vs-rest
ROC-AUC. Two derived binary tasks: manipulated (N∪P∪F vs A) and AI-involved (P∪F vs A∪N), each
with AUC, accuracy, precision, recall, F1, and **FPR / TPR at val thresholds for 5 % and 1 % FPR**.
Critical error rates: **A→AI** (false AI accusation) and **N→AI** (manual edit misattributed to AI).

**(b) AI-edit attribution** (given an edited region)
AUC and accuracy for separating N regions from P regions, measured three ways: (i) with
ground-truth masks (attribution in isolation), (ii) with predicted masks (end-to-end) and
(iii) in reference-aware mode with the original. Report the misattribution rate N→AI at a fixed
P-recall, and the share of `uncertain` outputs.

**(c) Region localisation**
Pixel F1 and IoU at the **val-chosen fixed threshold** (primary), pixel AUC, and the per-image
best-threshold F1 (labelled as an optimistic upper bound, comparable to the TGIF paper). Reported
separately for AI regions (class 2), non-AI regions (class 1) and regenerated context (class 3);
by mask type (segm / bbox / random), mask area bins and sp vs fr. Ignore band excluded.

**(d) Calibration** (needed for AAWF fusion): ECE and Brier score of image-level probabilities, before and after temperature scaling.

---------------------------------------------------------------------------------------------------
## 6. Robustness and generalisation protocol
| Axis | Train-time augmentation | Held-out test conditions |
|---|---|---|
| JPEG | q 60-100 | q 95 / 75 / 50 |
| WEBP | none | q 80 / 60 (TGIF protocol), **unseen** |
| Resize | ×0.5-1.5 | ×0.5 / 0.75 / 1.25 |
| Blur | σ ≤ 0.8 | σ 0.5 / 1.0 (1.0 **unseen**) |
| Social-media chain | none | long side 1080 + JPEG 85, **unseen** |
| Generators | SD2 only | SDXL, Firefly, FLUX ×3, GLIDE, SD1.5/3 (OpenSDI), SID-Set |
| Non-AI methods | Telea / NS / shift-map / copy-move / splice | DEFACTO, CASIA v2, COVERAGE (IMD2020 if verified) |

For every condition, report AUC (does the ranking survive?) **and** fixed-threshold FPR/TPR (is
the threshold still valid?). CIFAKE showed these can diverge.

---------------------------------------------------------------------------------------------------
## 7. Leakage prevention
1. **Group registry:** every image gets a `group_id` (`coco:<id>`, `megalith:<id>`,
   `openimages:<id>`, ...). The original, all its edited variants, all mask types, all generators
   and our own non-AI edits share it. Splits are assigned per group; TGIF official splits are authoritative.
2. Our non-AI edits use only originals and splice donors **from the same split**.
3. **Cross-dataset id filtering** (measured so far): CocoGlide 280/512 ids in TGIF (193 in train),
   SuSy 150/300 sampled reals in TGIF, OpenSDI `entire` reals are COCO-named (check pending),
   DEFACTO COCO ids (check pending).
4. After id filtering: exact-hash and perceptual near-duplicate checks (pHash + DINOv2 cosine)
   across all sources, since TGIF re-fetched Flickr originals and so pixel hashes can differ from COCO files.
5. **Shortcut checks before training:** single-feature AUCs for file format, image size (SD2-fr is
   always 512x512, a size shortcut), mask area and shape, boundary softness (PS feathering), and
   global colour shift (SDXL-fr). Mitigations: resize augmentation, size-stratified reporting,
   matched masks between N and P, and identical encoding for all classes.
6. Pairing guard (implemented): pair edited image ↔ intended mask/original by (split, category, COCO id,
   mask type) and equal pixel size. Accept only if diff↔mask AUC ≥ 0.95 and ≥ 90 % of out-of-mask
   pixels are identical (spliced), or AUC ≥ 0.65 and ≤ 50 % identical (regenerated). Otherwise quarantine.

---------------------------------------------------------------------------------------------------
## 8. Roadmap
| Milestone | Content | Where | Compute (estimate, to be measured in the M1 pilot) | Exit criterion |
|---|---|---|---|---|
| **M0** ✔ | Plan, data verification, labelling fix | laptop | done | this document |
| **M1** Data infrastructure | TGIF subset download (on Colab, direct from imec), group registry, collision-safe pairing, label maps, all id/near-dup checks, shortcut report | Colab CPU + laptop for analysis | ~30 GB download/session; ~2-4 h | leakage + shortcut report clean or mitigated |
| **M2** Non-AI edit generation | 5 methods × matched masks; visual QA; shortcut check N vs P (boundary, noise, size) | laptop CPU (8 threads) or Colab CPU | ~20k edits, ~1-3 h | QA sheet; no single-feature AUC > 0.75 between N and P except fill-method cues |
| **M3** Baseline B0 | Forensic patch features at native resolution, 4-class random forest; full metric code | laptop CPU | < 1 h | metrics pipeline validated on val |
| **M4** Main model B1→B3 | Frozen DINOv2 + residual + context heads; on-the-fly augmentation; checkpoints to Drive | Colab T4 | ~25 img/s → ~45k imgs/epoch ≈ 30 min; 6-10 epochs ≈ 3-5 h per run, ~4-6 runs | each component justified on val |
| **M5** Evaluation | In-distribution test; unseen generators; external sets; robustness grid; reference-aware mode; calibration | Colab T4 (inference) | ~1.5 h per full grid | pre-registered report |
| **M6** AAWF interface | Schema 0.3 output + reliability fields; no fusion | laptop | small | schema tests |

Storage: TGIF is 70 GB, but the laptop has **30 GB free on D:** and 7 GB on C:. So all bulk data
lives on the Colab VM (re-downloaded per session from imec). Only test subsets, reports and model
checkpoints (< 100 MB) go to Drive and the laptop. Planned subset: TGIF val + test (15.8 GB) +
train `orig`, `masks`, `sd2-sp`, `sd2-fr` (≈ 26 GB). SDXL-fr, PS-sp and FLUX test only.

---------------------------------------------------------------------------------------------------
## 9. Open decisions and risks
* DEFACTO licence is unstated: use it as a test set only unless clarified.
* GIM availability is unverified; IMD2020 / Korus need verification.
* SID-Set test needs the authors; the public val split is used instead.
* Free Colab sessions can end at any time: checkpoint every epoch to Drive.
* Class-F training data (OpenSDI SD1.5) must be id-filtered against TGIF before use.

---------------------------------------------------------------------------------------------------
## 10. Implementation status (v3)
| Component | File | State |
|---|---|---|
| Pixel labels (5 incl. ignore), 4 image classes, edit kinds | `ai_detection_module/labels.py` | done, tested |
| TGIF streaming fetch (category subsets, safe paths, logs) | `ai_detection_module/data/tgif_fetch.py`, `tools/tgif_pilot_fetch.py` | done; pilot fetched |
| TGIF pairing + validation + observed change maps + manifest rows | `ai_detection_module/data/tgif.py` | done; test split 602/618 valid |
| Matched non-AI edits (Telea, NS, copy-move, splice) | `ai_detection_module/data/nonai.py` | done; 576 test + 789 train |
| Group registry, split/external leakage, exact duplicates, matched authentic | `ai_detection_module/data/registry.py` | done |
| Shortcut analysis (size, format, bytes, source, mask area) | `ai_detection_module/data/shortcuts.py` | done |
| Tile loader (class-independent augmentation, cell targets, torch wrapper) | `ai_detection_module/data/loader.py` | done; 36 ms/image on CPU |
| Metrics: image level (1 %/5 % FPR), attribution, localisation, calibration, grouped bootstrap | `ai_detection_module/phase2_metrics.py` | done, tested |
| OpenSDI sampler | `tools/opensdi_sample.py` | done; `entire/real` still missing |
| Pilot driver + report | `tools/phase2_pilot.py`, `reports/PHASE2_M1_PILOT_REPORT.md` | test split complete; training run interrupted (low memory) |
| Tests | `tools/test_phase2.py` (13 tests) + `selftest` section [6] | all pass |

Protocols fixed for training (M3): training = TGIF train SD2 (sp + fr) + matched N + matched A
(+ F/A/P from OpenSDI SD1.5 once overlap and edit type are verified); validation = TGIF val
(thresholds, model selection, calibration); in-distribution test = TGIF test; unseen generators =
SDXL-fr, PS-sp, FLUX, CocoGlide (193 overlapping ids removed from training), OpenSDI test
SD2/SDXL/SD3/FLUX, SID-Set val, LaMa (separate row). Robustness = §6. CIs = cluster bootstrap by `group_id`.

---------------------------------------------------------------------------------------------------
## 11. v4 (2026-11-19): moved to Colab, resumable, rejection diagnostics
* All remaining verification runs in `colab/Phase2_Data_Infrastructure.ipynb` (guide: `docs/PHASE2_COLAB_GUIDE.md`).
  Nothing memory-intensive runs on the laptop.
* New package modules: `data/progress.py` (resumable units, atomic parts), `data/rejects.py`
  (diagnostics), `data/nonai_build.py`, `data/opensdi.py` (bounded scan, analysis, sample),
  `data/probe.py` (pixel shortcut probe), `data/lama.py` (ONNX LaMa + audit), and
  `data/resources/external_ids.json` (measured id sets + the 16 laptop rejects). Tests live in
  `ai_detection_module/tests_phase2.py` (21 tests; `tools/test_phase2.py` wraps them).
* **Pairing rule addition (data validity, fixed before the Colab run):** a regenerated pair that fails
  the primary rule is accepted as `validation_path = shift_corrected` only if, after removing a global
  per-channel affine colour shift, the best evidence AUC (corrected / structural / high-pass) is ≥ 0.85
  **and** no mask of the same photo covering a *different* region (overlap coefficient < 0.5) fits
  better by ≥ 0.05. A large change outside the mask is not treated as evidence of mispairing.
* Fix found in the laptop dry run on real files: the other mask type of the same object (segm inside
  its bbox) had been counted as a competing mask. It is now a "same-region alternative".
* Dry-run result on the 16 laptop rejects (real files, laptop, small): **13 SDXL-fr accepted via shift
  correction** (raw AUC 0.51-0.63 → corrected 0.85-0.96; per-channel gains 0.76-1.26). **3 SD2-fr
  remain quarantined** (best corrected evidence 0.73-0.82). The Colab run re-checks them with all masks present.
* OpenSDI partial edits get `edit_kind = unverified_partial`, which the label builder refuses,
  until the notebook measures (from id-matched fake/real pairs) whether they are spliced or regenerated.
* LaMa: Carve/LaMa-ONNX `lama_fp32.onnx` (Apache-2.0, 512 px input). Window crop around the mask,
  composite into the mask only, reference PSNR check ≥ 30 dB before use, audit of the class/kind/
  family/test-only flags, reported as its own family.

## 12. v5 (2026-11-20): Colab run 1 reviewed
See `reports/PHASE2_READINESS_REPORT.md`. Run-1 outputs are preserved in `data/colab_runs/phase2_run1_20261120/`.
Findings that change the plan (labels and splits are unchanged):
* OpenSDI `entire/real` = COCO **train2017** (pixel-identical); `entire/fake` shares the COCO id it was prompted from. OpenSDI_train and
  OpenSDI_test share 4,888 COCO ids, so class F training candidates must exclude every id present in OpenSDI_test.
* OpenSDI partial edits are mixed (mostly regenerated; some spliced; the paper adds copy-paste and splicing), so they stay `unverified_partial`.
* OpenSDI_test contains 4,000 flat keys (PNG = fake, JPEG = real); they are excluded.
* The class F shortcut gate fails (canonical probe AUC 0.82 vs same-source A). Class F is built and gated as in readiness report §5.
* The LaMa reference check failed (23.06 dB), so LaMa stays excluded until it passes.
* Notebook v5 refuses non-persistent storage and adds snapshots, verified dataset archives, restore after a reset, and checkpoint backups.

## 13. v6 (2026-11-20): decisions D1–D4, run 2 preparation
Decisions D1–D3 are implemented as annotations (readiness report §9). The D4 size plan is in `docs/PHASE2_DATASET_SCALE_PLAN.md`
(recommendation: T2 + D5). The test split is frozen (`resources/frozen_test_split.json`). Class F comes from paired OpenSDI_train
`entire/sd15` ids, split 70/15/15 by a photo-id hash; the test part is a *candidate* pending approval. The notebook guide is `docs/PHASE2_COLAB_GUIDE.md` (v6).
