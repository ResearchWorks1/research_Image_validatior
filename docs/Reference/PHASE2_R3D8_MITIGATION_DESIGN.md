# R3-D8 CPU-only shortcut-mitigation investigation: design v2 (approved design + corrections, implemented)

**v2: 2026-11-25.**
* Design v1 (`PHASE2_R3D8_MITIGATION_DESIGN_v1.md`) was approved by you with corrections 1–12. This version includes them.
* Implemented in `experiments/r3d8/`. The exact machine-readable specification is `experiments/r3d8/aawf_r3d8/resources/config.json` (sha256 in §11). Where this text and the config differ, **the config is authoritative**.

**Status: EXPLORATORY PILOT.**
* A pass here does **not** establish decision-grade acceptance.
* Any treatment must be re-confirmed on decision-grade (non-pilot) data after a separate CP2 approval.
* CP2 and Phase 3 remain **not approved**.
* LaMa stays excluded; CLIP QC stays record-only; E1 is retained; the SDXL recipe is unchanged.

**Fixed throughout:**
* the 0.65 gate;
* the frozen splits and the frozen test split;
* labels, prompts, seeds;
* all run 3 data and evidence (read-only; inputs checksum-verified);
* no image generation;
* original images never modified: treatments run in memory on copies.

## 1. Partitions
| Set | Pairs | Use |
|---|---|---|
| **S: selection** (training split; SDXL 46, PixArt 39, SD3.5 34) | 119 | **all** selection |
| **C: confirmation** (validation split) | 28 | once, after the lock; never used to re-choose |
| **T: testing_candidate** | 28 | **untouched** |
| **X: FLUX** | 55 | exploratory report after the lock; never in any rule |

* **Code guard:** `guard_selection` refuses any S row that is not a training-split pair of a training generator.
* **Lock enforcement:** C and FLUX are loaded only after the lock file exists with a matching sha256.

## 2. Pipeline, order and seeds
**Per image:** load the stored file (F2: E1 JPEG; A: original COCO JPEG) → `probe.matched` tile (512², JPEG q U[70, 95]) → **P ops** → [**A ops**] → measure.

**Views:**
* Fit view = P + A (training).
* Score view = P only (inference).
* An A-only arm is therefore fitted on treated images and **scored on untreated images** (correction 11).

**Fixed op order within any arm:** downscale → colour_norm → colour_jitter → blur → noise_floor → noise → jpeg → loader. `validate_config` refuses any other order.

**Seeds:**
* `seed_of(*parts) = int(sha256("r3d8|" + "|".join(parts))[:16], 16) mod 2^63`.
* The matched tile uses `seed_of("matched", sample_id, 0)`, the same for every arm (paired design).
* P ops use `seed_of(arm, seed, sample_id, "p")`; A ops use `seed_of(arm, seed, sample_id, "a")`.
* **No label enters any seed or op**; a test checks that `views()` has no label argument.
* Stochastic arms run with seeds **0, 1, 2**; deterministic arms with seed 0.
* Each A op is applied with p = 0.5 (one coin per op), except `loader`, which uses its own probabilities.

## 3. Treatment grid (approved; 32 arms, 82 evaluations per set)
| Arm | Kind | Ops |
|---|---|---|
| B0 | baseline | none |
| L0-A | A | existing training loader (reference) |
| N1/N2/N4/N8-P and -A | P / A | Gaussian noise σ 1, 2, 4, 8 per pixel and channel |
| NF2/NF4/NF6-P | P | noise floor: achromatic noise up to a grey-level Immerkær σ target of 2, 4, 6 |
| B0.4/B0.8-P and -A | P / A | Gaussian blur σ 0.4, 0.8 |
| D0.75/D0.5/D0.33-P | P | INTER_AREA downscale of the tile |
| CJ0.1/0.2/0.4-A | A | colour jitter: brightness, contrast, saturation factors U[1−δ, 1+δ] |
| CN-P | P | grey world → saturation mean 0.30 → luminance mean 0.45, std 0.22 |
| Q50-70, Q30-50 (-P and -A) | P / A | JPEG re-encode q U[50, 70], U[30, 50] |
| **K1-P** | P | downscale 0.5 → noise floor 4 |
| **K2-P** | P | downscale 0.5 → colour norm → noise floor 4 |
| **K3-PA** | P + A | P: noise floor 4; A: colour jitter 0.2 |
| **K4-A** | A | colour jitter 0.2 → blur 0.4 → noise 2 (each p 0.5) |

**Reserved held-out robustness conditions are excluded (correction 8):** blur σ ≥ 1.0, WebP, and social-media chains (`loader.AugConfig.held_out`). `validate_config` refuses them.

## 4. Measurements (feature definitions)
* **Probe-10:** the gate probe, unchanged (`probe.FEATURES`).
* **Probe-R** (16 features, independent; sealed until the lock):
  * KV 5×5 SRM residual std and excess kurtosis at scales 1, ½, ¼;
  * radial power-spectrum log-log slope (r ∈ (0.02, 0.9], 64 bins);
  * power share in 4 radial bands;
  * Immerkær σ;
  * Sobel gradient p50 / p90 / p99;
  * mean Laplacian std of Cr and Cb.
* **Probe-C:** frozen CLIP ViT-B/32 (`openai/clip-vit-base-patch32` @ `3d74acf9…`), L2-normalised image embedding, linear probe.
* **Content preservation** (over images to which the policy applied an op; treated vs untreated tile; downscaled views are upsampled with INTER_CUBIC for comparison):
  * CLIP image–image cosine;
  * caption-score change;
  * PSNR (from the mean MSE);
  * SSIM (Wang 2004, σ 1.5);
  * **pHash** Hamming distance (63-bit; median, and shares ≤ 4 and ≤ 10);
  * **ELA** map correlation (q 90).
* **Local-edit evidence, LEP (correction 9):**
  * **Data:** TGIF **training-split** edited images with masks: sd2-sp, sd2-fr, sdxl-fr and ps-sp. **Errata (2026-11-25): ps-sp is Adobe Firefly (AI), not non-AI; SDXL-fr and PS-sp are reserved for unseen tests by the partial-edit plan. See the errata in results/reports/PHASE2_R3D8_VALIDATION.md.** 40 photos per variant, one row per photo, fixed hash order. Never testing, validation or a frozen-test-split group.
  * **Preparation:** each image is resized to 512², JPEG-encoded (q U[70, 95], fixed seed), and given the arm's **P ops** (the inference view).
  * **Patches:** a 16 × 16 grid. Features: Immerkær σ, log Laplacian variance, hf ratio, KV-residual kurtosis, ELA mean. Each feature is centred on the image median, so it measures **patch inconsistency**. Edited = mask fraction ≥ 0.5; clean = 0.
  * **Probe:** logistic, GroupKFold(5) by image, OOF AUC, with a CI over images.
  * **Breakdown:** all images, and **small regions** (mask < 10%), separately for AI and non-AI edits.
  * **Diagnostic:** patch noise inconsistency.
  * A-only arms do not change the inference view, so their LEP is unchanged by definition.
* **Feature diagnostics:** single-feature AUCs with direction (median F vs A); leave-one-feature-out; group ablations (smoothness, colour, JPEG). These are analysis only and never a mitigation.
* **Per generator (correction 3):** probe-10 per generator with CI, plus the 3 × 3 transfer matrix, for every arm.

## 5. Statistics
* **Model:** StandardScaler + LogisticRegression (max_iter 2000), as in the gate.
* **Cross-validation:** GroupKFold(5) by source photo, out-of-fold scores.
* **Bootstrap:** 95% percentile CI, B = 2000 resamples of source photos (both images of a pair together). The same resamples are used for every arm of a set, so comparisons are paired.
* **Multiple comparisons (correction 2):**
  * A2 tests H0: AUC_arm ≥ AUC_B0 with a one-sided paired bootstrap p = (1 + #{Δ ≥ 0}) / (B + 1).
  * Stochastic arms use the **maximum p over the 3 seeds** (an intersection-union test, valid without further correction).
  * **Holm-Bonferroni** across all 31 non-baseline arms, α = 0.05.
  * With B = 2000 the smallest attainable p is 0.0005, below Holm's first threshold (0.05 / 31 = 0.0016).
  * The other criteria are pre-registered decision rules, not significance tests. Requiring every seed is conservative.

## 6. Selection on S (probe-R is **not** used, correction 1)
A **candidate** must pass all of the following:

| # | Rule |
|---|---|
| A1 | probe-10 pooled AUC ≤ **0.65** in every seed (approved gate) |
| A2 | Holm-adjusted p < 0.05 (a real reduction vs B0) |
| A4 | median CLIP cosine ≥ 0.95 **and** mean caption change ≥ −0.01, every seed (provisional, approved) |
| A5 | probe-C AUC ≥ B0's − 0.05, every seed (provisional, approved) |
| A6 | deployable: P, or A scored on untreated images (by construction) |
| A7 | **for every training generator, the 95% CI lower bound of probe-10 ≤ 0.65**, every seed. A pooled pass may not hide a generator significantly above the gate (correction 3) |
| A8 | **LEP (AI edits):** AUC drop ≤ 0.05 for all images **and** for small regions, every seed. A-only arms pass by definition. **PROVISIONAL, new in v2 for correction 9: you may change or remove it before the Colab run** |

**Choice:** the highest PSNR among candidates. Ties (< 0.01 dB) go to the fewest ops, then the grid order.

**Lock:** `selection_frozen.json` is written once, with `.sha256`. It cannot be rewritten with different content, and later stages verify it.

## 7. After the lock (in this order)
1. **Probe-R veto (correction 1):**
   * Probe-R features were computed in the same pass but **sealed**; selection code never reads them.
   * The locked arm must have probe-R pooled AUC ≤ 0.65 in every seed.
   * If vetoed, the result is **"no accepted treatment"**, with **no fallback** to another arm.
   * Probe-R for all arms is then reported as a post-lock diagnostic only.
2. **Validation C (28 pairs):**
   * **Primary:** probe-10 fitted on S, scored on C, with a CI over C pairs.
   * **Secondary:** within-C out-of-fold AUC, probe-R (fit S, score C), probe-C, and per generator.
   * **CONFIRMED:** primary ≤ 0.65 **and** probe-R ≤ 0.65 in every seed.
   * **NOT CONFIRMED:** some seed's primary CI lower bound is > 0.65.
   * **INCONCLUSIVE:** otherwise.
   * B0 is also reported on C.
   * **No retuning after confirmation (correction 7).**
3. **FLUX (exploratory):** B0 and the locked arm. Within-FLUX AUC; probe-10, probe-R and probe-C fitted on S and scored on FLUX.

## 8. Possible outcomes
| Outcome | Meaning |
|---|---|
| No candidate | Simple class-independent processing cannot remove the cue without failing a preservation criterion. This is evidence for the other R3-D8 options |
| Candidate, vetoed by probe-R | The cue moved to statistics the gate does not measure, so it is not solved |
| Candidate, veto passed, CONFIRMED | A candidate for a **new small pilot** only. It needs decision-grade confirmation after a CP2; this experiment does not adopt it |
| INCONCLUSIVE or NOT CONFIRMED | Reported as is. No retuning |

## 9. Deployment scope (correction 10)
* A locked **P** treatment would be applied **only to the AI-indicator branch's input**.
* Localisation, ELA, pHash and ownership-verification branches keep **untreated** images, unless separate evidence (LEP, ELA, pHash results) supports otherwise.
* Stored images are never altered.
* A random P op (noise floor) needs a fixed per-image seed at inference.
* Downscale and blur reduce the detail available for small edits; A8 and LEP-small measure that.

## 10. Limitations
* Small samples: CI half-width about ±0.07 on S, about ±0.12 per generator, about ±0.15 on C.
* Linear probes are not a trained detector. Probe-C is only a proxy for useful information, and LEP is a simple patch probe, not a localiser.
* Synthetic noise may itself become a learnable artefact for a deep model.
* F2 and its source share a caption, not the scene.
* The A4, A5 and A8 values are provisional pilot criteria.
* The pilot confounders (SDXL ×0.625, fp16 on a T4, NF4 FLUX) remain.

## 11. Implementation, reproducibility and checks
* **Code:**
  * `experiments/r3d8/aawf_r3d8/mitigation.py` (ops, features, statistics, criteria, lock);
  * `runner.py` (stages);
  * `tests_r3d8.py` (16 tests);
  * `build_r3d8.py` (resources, notebook, package).
* **Package:** `experiments/r3d8/dist/aawf_r3d8_package.zip` = the **v10 package files byte for byte** + `aawf_r3d8/`. All three test suites run in cell S.
* **Config:** sha256 recorded in `R3D8_PACKAGE_INFO.json` and printed by the notebook. The notebook refuses a stored config that differs.
* **Inputs:** sha256 of every run-3 and run-2 file used is checked against the laptop import records (`resources/inputs.json`).
* **Recorded:** versions of Python, numpy, OpenCV, Pillow + libjpeg-turbo, scikit-learn, scipy, torch, transformers; the package sha256; the LEP selection with image sha256s.
* **Stage 0 on the laptop:** pooled **0.8345 [0.7969, 0.8712]**, per generator 0.9253 / 0.8555 / 0.787, every single-feature AUC identical. **Max abs diff 0.0000**, with different library versions from Colab.
* **onnxruntime:**
  * The R3-D8 notebook does not need it.
  * The run-3 CPU notebook builder now pins `onnxruntime==1.32.0`, imports every dependency before any stage, and records the version in I2.
  * The builder outputs go to `colab/next_build/`.
  * The v10 notebooks are unchanged, and the v10 builder is archived in `tools/archive_v10/`.
