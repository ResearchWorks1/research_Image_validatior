# The class F shortcut probe: exact metric and methodology

Code: `ai_detection_module/data/probe.py`.
The run-3 additions are `oof_scores`, `group_bootstrap_ci`, `probe_report` and `transfer_matrix`.
The approved threshold is unchanged: **0.65**.

## 1. Question it answers
Can a **trivial** classifier tell class F from authentic photos using only simple image statistics? If it can, then a deep detector
trained on that data could reach a high score by learning those statistics (encoding, size, source pipeline) instead of anything that generalises.
**The probe is a diagnostic for dataset shortcuts, not an AI detector, and its AUC is never a detection accuracy.**

## 2. Inputs
**Two sets of images:**
* **Gate contrast:** F2 images (positive) and **their own source photos** (negative). Same content and same source photo, so semantics cannot separate them.
* **Pooled:** all three training generators together.
* **Per generator:** each generator separately.

**10 statistics per image** (`probe.features`):
| Statistics | Measured how |
|---|---|
| width, height, log pixel count, aspect ratio | as given |
| JPEG 8×8 grid strength | gradient on block boundaries ÷ elsewhere |
| sharpness | log variance of the Laplacian |
| `hf_ratio` | share of spectral energy above half the Nyquist radius |
| colour | mean saturation, mean brightness, brightness standard deviation |

## 3. Preprocessing policies (applied identically to both classes before measuring)
| Policy | What it does | Role |
|---|---|---|
| `raw` | the files as stored | shows raw dataset traces |
| `loader` | the training loader's class-independent augmentation | what a model would see in training |
| `canonical` | long side resized to U[448, 1024], then JPEG q U[70, 95] | strong canonicalisation |
| **`matched`** | random square crop of the short side → 512×512 → JPEG q U[70, 95] | **gate policy**: what a tile-based model sees; removes size and aspect |

## 4. Statistic
1. **Model:** standardise the features, then logistic regression (`max_iter=2000`).
2. **Folds:** 5-fold **GroupKFold by source photo** (`group_id = coco:<id>`). An image and its source photo are always in the same fold, so no photo is in both fitting and scoring.
3. **Metric:** **out-of-fold ROC-AUC** over all images = `probe_auc`. 0.5 means no information; 1.0 means perfectly separable.
4. **Single-feature AUCs:** reported as `max(AUC, 1 − AUC)` per feature. These identify *which* trace separates the classes.

## 5. Decision rule (approved, unchanged)
* **Gate = `probe_auc` under `matched`, pooled over the training generators, point estimate ≤ 0.65 → PASS, otherwise FAIL.**
* The notebook's old "WARN" band (0.65–0.75) is **not** a pass.

## 6. Statistical uncertainty (new in run 3, reported next to the gate, does not change it)
* **95 % CI:** percentile bootstrap (2,000 resamples) of the AUC of the fixed out-of-fold scores, resampling **source photos** with replacement.
  Both images of a photo move together.
* **`ci_includes_gate`:** true when 0.65 lies inside the CI, i.e. the PASS/FAIL conclusion is statistically uncertain at this sample size.
* **Pilot size:** 60 pairs per generator (120 images) give CIs about ±0.09 wide; pooled, 180 pairs give about ±0.05.
  **A pilot PASS or FAIL is indicative.** The decision-grade gate is computed on the full training split.

## 7. Further analyses (reported, no approved thresholds)
* **Per-generator probes:** the same statistic for each generator, with CIs.
* **Transfer matrix:** fit on generator *a*'s F-vs-A, score generator *b*'s.
  * High off-diagonal AUC: the cue is **shared** across generators. Possible causes are a shared component, a model-family trait, or a generic generation trace.
  * Low off-diagonal AUC: the cues are generator-specific.
  * Read it together with the component-sharing report (`f2_component_hashes.json`).
* **VAE round-trip control:** real source photos encoded and decoded by each generator's VAE, with no generation, against the originals.
  If this separates as well as F2 does, the decoder is a **possible** cause of the cue.
  It is evidence of a possible cause, **not proof** of a generalisable AI characteristic (user instruction, 2026-11-21).
* **Source domain:** COCO-train photos against TGIF originals, and F2 against TGIF A/N/P.
  This measures dataset processing differences between our sources and TGIF. **No threshold is approved (decision D11): reported as BLOCKED.**
* **Metadata:** `shortcuts.analyze` single-feature AUCs on width, height, pixel count, bytes, bytes/pixel, format and size bucket.
  Flags at ≥ 0.70 (warn) and ≥ 0.90 (critical).

## 8. What the probe cannot show
* A **low** AUC does not prove there is no shortcut. A deep network can use cues these 10 statistics miss.
  The probe is a necessary check, not a sufficient one.
* A **high** AUC does not identify the cause. The diagnostics above narrow it down, but only held-out tests can show what generalises
  (unseen generator FLUX, OpenSDI per generator, CocoGlide/SuSy).
