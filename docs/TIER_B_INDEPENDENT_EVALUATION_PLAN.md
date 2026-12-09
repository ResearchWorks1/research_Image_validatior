# Tier B independent evaluation data: sample-size and resource analysis (PLANNING ONLY)

* **Status:** planning approved 2026-11-26; **N = 400 (100 per generator) provisionally accepted 2026-11-27, with 500 as the alternative.** **No generation:** the actual generation needs separate approval after the improved detector and the independent evaluation protocol are frozen.
* **Unchanged:** the 28 test candidates stay untouched; CP2 NOT APPROVED; Phase 3 NOT APPROVED; F2 gate 0.65.
* Numbers come from the Run 3 manifests and archives, or from simulations (script: session scratchpad `tierb.py`; output reproduced below).

## 1. Purpose
* Provide **fresh, never-seen source photos** to confirm (or refute) AAWF-F2 / R3-D10-b findings, which so far rest on development data (119 photos).
* Primary targets to estimate: worst-condition authentic FPR (≤ 0.10), minimum per-condition TPR (≥ 0.50), worst-condition AUC (≥ 0.75), per generator and on an unseen generator.

## 2. Statistical precision
Wilson 95% upper bound on an observed authentic FPR, per condition (n = authentic photos per condition):

| n | observed 0.05 | observed 0.07 | observed 0.10 |
|---|---|---|---|
| 100 | 0.112 | 0.138 | 0.174 |
| 200 | 0.090 | 0.114 | 0.149 |
| 300 | 0.081 | 0.105 | 0.139 |
| **400** | 0.076 | **0.099** | 0.133 |
| **500** | 0.073 | 0.096 | 0.129 |

**Worst-of-10-conditions problem.** The worst observed condition is biased upwards, because the maximum is taken over 10 noisy estimates. Simulation (20,000 runs, independent conditions):

| n | P(worst observed > 0.10 \| true FPR 0.07 in every condition) | P(worst observed ≤ 0.10 \| true FPR 0.05 everywhere) |
|---|---|---|
| 100 | 0.62 | 0.89 |
| 200 | 0.35 | 0.99 |
| 300 | 0.18 | ≈ 1.00 |
| **400** | **0.09** | 1.00 |
| **500** | **0.05** | 1.00 |

So a detector with a true FPR of 7% in every condition would "fail" the 10% worst-condition target by chance 35% of the time at n = 200. At 400–500 that drops to 5–9%.

* Conditions applied to the same photos are positively correlated, which makes the real maximum less inflated than in this independent-condition simulation (conservative).
* **The 400–500 range you prefer is statistically justified; 200 is marginal.**

**AUC precision** (Hanley–McNeil, AUC 0.90, one condition): ±0.031 at n = 200, ±0.022 at 400, ±0.020 at 500.

**Generator-specific sample sizes.** With balanced coverage over 4 generators (3 training + 1 held-out), each photo is assigned to one generator, as in the pilot. Per generator:

| N | per generator |
|---|---|
| 200 | 50 |
| 300 | 75 |
| 400 | **100** |
| 500 | **125** |

* Per-generator AUC CI ±0.044 (n 100) to ±0.040 (125).
* Per-generator TPR at 0.50 has a Wilson half-width of about ±0.10 (n 100).
* Authentic FPR uses **all** N photos (authentic photos do not depend on the generator).

**Multiple conditions:**
* report per-condition Wilson intervals and the worst condition with a **photo-cluster bootstrap** (source-grouped: all conditions and types of a photo resampled together);
* pre-register the 10 + 8 conditions, plus the reserved conditions (blur ≥ 1.0, WebP, social chains) used **only** here.

## 3. Resources (from Run 3 T4 measurements)
| Generator | Seconds per image (mean / median, T4) | F2 storage per photo (E1 + master + native PNG) |
|---|---|---|
| SDXL | 24.3 / 24.7 | about 1.6 MB |
| SD3.5-medium | 17.5 / 17.7 | about 1.0 MB |
| PixArt-Σ 512 | 4.4 / 4.3 | about 0.8 MB |
| FLUX.1-schnell (held out) | 5.4 / 5.4 | about 0.9 MB |

* **Plus:** VAE round trip (E1 + PNG) about 0.6 MB per photo; source JPEG about 0.16 MB. Average **about 1.9 MB per photo** in total.
* **Generation time:** a balanced mean of 12.9 s per image, plus VAE about 1 s, about 10% rejections and QC, plus model loading of about 10–15 min per generator.

| N photos | T4 GPU time (estimate) | Drive storage | Free-Colab sessions |
|---|---|---|---|
| 200 | about 1.5–2 h | about 0.4 GB | 1 |
| 300 | about 2–2.5 h | about 0.6 GB | 1–2 |
| **400** | about 2.5–3.5 h | about 0.8 GB | 2 (resumable) |
| **500** | about 3–4 h | about 1.0 GB | 2–3 (resumable) |

**Feature extraction** for AAWF evaluation (CLIP + DINOv2, 18 conditions + reserved) is about 1.5–3 h CPU per 100 photos, or about 20–30 min on a T4.

## 4. Source selection and leakage controls
* **COCO source photos disjoint** from every photo used so far:
  * the Run 1 / 2 / 3 pilots (240 sources), including the 28 test candidates;
  * the frozen test split (905 rows / 83 photos);
  * TGIF photo IDs, including the R3-D8-exposed list;
  * CIFAKE and SuSy evaluation sets.
* **Near-duplicate screening:** perceptual hash (pHash, Hamming distance ≤ 8) and CLIP-embedding cosine > 0.95 against all previously used photos; flagged photos replaced before generation, with the rule pre-registered.
* **Balanced generator coverage:** fixed hash-based assignment, equal counts per generator; FLUX held out entirely.
* **Same frozen pipeline:**
  * Run 3 recipes, E1 encoding with the source tables;
  * VAE round trips for all four decoders;
  * the same QC (NCC < 0.60, CLIP QC record-only);
  * no retuning.

## 5. Known limitation: the existing F2 shortcut
* F2 failed the dataset gate (0.835 > 0.65): F2 images are systematically smoother than their sources. Fresh F2 images made with the same pipeline will carry the same property.
* Tier B therefore **cannot** show that a detector avoids the smoothness shortcut by AUC alone. It must report:
  * the degraded-authentic false-positive rates (the robustness targets);
  * smoothing-matched controls (equal blur applied to both classes);
  * the VAE-aligned pairs.
* The 0.65 gate stays unchanged; Tier B is an *evaluation* set, not a training set, and does not approve CP2.

## 6. External datasets (exploratory domain-shift tier, Tier C)
* Publicly licensed real / AI sets, licence-checked before use. For example, the SuSy test sets already used in Phase 1; others only after a licence review.
* Reported separately, never pooled with Tier B, never used for tuning.

## 7. Recommendation
* **Plan for N = 400** (100 per generator; 3 training generators + FLUX held out). This gives:
  * a worst-condition false-failure probability of about 9% for a true 7% detector;
  * an authentic-FPR Wilson upper bound of 0.099 at an observed 7%;
  * about 2.5–3.5 T4 hours and about 0.8 GB.
* **N = 500** improves these to 5% / 0.096 for about 1 more T4 hour.
* Generate only after:
  1. the AAWF-F2 and R3-D10-b results are reviewed;
  2. the final detector and evaluation protocol are frozen;
  3. your separate generation approval.

## 8. Assumptions behind the worst-condition probabilities (added 2026-11-27)
1. **Independence across conditions (simulation assumption).** §2's table draws the 10 per-condition FPRs as independent binomials.
   * In reality all conditions are applied to the **same** authentic photos, so their false-positive indicators are **positively correlated**: a photo that is borderline under blur σ 0.8 is likely borderline under σ 0.6 or downscaling.
   * Positive dependence reduces the number of effectively independent conditions, so the true probability that the worst condition exceeds 0.10 by chance is **lower** than tabulated. The table is a **conservative (pessimistic) bound** for a detector whose true FPR is 7% everywhere.
   * For a detector whose true FPRs **differ** between conditions, the worst condition is driven by the truly worst one, and the table does not apply directly.
2. **Repeated variants.** Each source photo appears under 18 conditions and 2 image types (and, in F2, 3 view seeds).
   * These are **not** independent observations. Precision is governed by the number of **source photos**, not the number of images.
   * All intervals in the plan are per-condition binomial over photos (one authentic image per photo per condition). Pooled multi-condition intervals must use the **source-grouped photo bootstrap** (all variants of a photo resampled together), never row-level binomial formulas.
3. **Equal true FPR across conditions:** an idealisation used only to calibrate the risk of a false "fail"; it is not an expected detector property.
4. **Binomial model per condition:** assumes photos are exchangeable draws from the target photo population (COCO-like natural photos). Domain shift (Tier C) is outside this model.

## 9. Pooled vs generator-specific precision (added 2026-11-27)
| Quantity | Uses | n at N = 400 | Precision (example) |
|---|---|---|---|
| Authentic FPR per condition (pooled over generators) | all source photos | **400** | Wilson upper 0.099 at an observed 7% |
| Worst-condition authentic FPR | all photos, max over conditions | 400 per condition | see §2 and §8.1 |
| Pooled AUC per condition | all photos (A vs F) | 400 pairs | ±0.022 at AUC 0.90 |
| **Generator-specific TPR / AUC** | photos assigned to that generator | **100** (125 at N = 500) | AUC ±0.044; TPR at 0.50 ±0.10 (Wilson) |
| FLUX held-out generator | its 100 photos | 100 | as above |

* **Pooled authentic-side estimates** (FPR, robustness) are precise at N = 400.
* **Generator-specific AI-side estimates** are about twice as uncertain, and any per-generator claim must be stated with those wider intervals.
* Generator-specific *authentic* FPR is not a meaningful split, because authentic photos do not depend on the generator. It is reported only as a sanity check.
