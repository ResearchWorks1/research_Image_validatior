# R3-D10-b v2 (erratum E1) AEROBLADE-style reconstruction distance: technical and scientific validation

**Reviewed 2026-11-29.** The run's output folder `data/incoming/r3d10b_aeroblade_v2/` (673 files) was used read-only; it is hash-identical before and after the review.

* **Frozen verdict: NOT SUPPORTED.**
  * Criteria: **B1 passes; B2 and B3 fail**; B4 qualifying passes; B5 qualifying passes.
  * It was recomputed independently from the saved per-photo distances and matches exactly.
* **Status:** exploratory, supporting experiment on development data. It is not integrated into AAWF.
* **Out of scope:** nothing here approves CP2 or Phase 3, and the F2 gate stays at **0.65**.

Supporting files:
* **Review record:** `data/colab_runs/r3d10b_v2_review/`
  * `review_record.json`;
  * `independent_recomputation.txt` / `.json`;
  * `results_tables.md`;
  * `results_digest.json`.
* **Integrity log:** `data/colab_runs/p2_review_integrity.txt`.
* **Review code:** `experiments/review_p2/`.
* **Figures:** `reports/figures/p2_validation/r3d10b_*.png`.

---

## 0. Summary

1. **Technical verification: everything passes.**
   * **Package and config:** the run used the approved v2 package `f834a6c6…9ff3a` and v2 config `8e0b448a…c272`, on a Colab T4 (torch 2.14.1+cu130).
   * **Freeze:** `6020807b…` was locked at 2026-11-29 09:14:09 UTC, before any validation or FLUX score was computed.
   * **Manifest:** 357 S score files (119 photos × 3 bank decoders), S_results and verdict all verify.
   * **v1 preserved:** the v1 config (`cbdceb60`) and the v1 package are unchanged.
2. **The mandatory real decoder and LPIPS checks passed before any scoring** (`real_checks.json`, `all_ok: true`).
   * All four real decoders gave finite reconstructions of a real photo: PSNR 24.7–30.1 dB (≥ 18 required), with LPIPS layer-2 values of 0.014–0.037.
   * The LPIPS layer-2 self-check (cell G) is OK.
   * The SDXL and PixArt weights matched their pinned hashes. SD3.5 and FLUX have no pinned hash in the frozen config; their weight hashes are recorded for provenance.
3. **Independent reproduction is exact.**
   * Photo lists were rebuilt from the stored run-3 manifests.
   * Every score, cross-fit fold, threshold (the C/X thresholds bit-exactly), count, Wilson interval, bootstrap AUC CI, p-value, B1–B5, Holm Q1–Q4 and the verdict were re-implemented from the frozen config text.
   * **0 mismatches** across S (383 values), C (328) and X (33).
4. **Clean detection passes B1 at the primary α 0.05 operating point:**
   * AUC **0.812** [0.755, 0.871];
   * TPR **0.603** (44/73) [0.488, 0.707];
   * FPR **0.068 (5/73)** [0.030, 0.151].
   * **Transparency note:** at the original α 0.10 operating point (now a diagnostic), FPR would be 8/73 = 0.110, above the 0.10 limit. **B1's pass therefore depends on the pre-execution erratum E1.** That is exactly the finite-sample case the erratum anticipated: AUC is unaffected and only the operating point changed. The erratum was approved before any result existed.
5. **It is not robust to smoothing or downscaling, so the verdict is NOT SUPPORTED.** Authentic FPR at the same threshold:

   | Condition | Authentic FPR (FP/73) | Increase over clean | Criterion |
   |---|---|---|---|
   | equal blur σ 0.8 | 0.452 (33/73) | +0.384 | B2 FAIL |
   | down 0.5 | 0.411 (30/73) | +0.342 | B3 FAIL |
   | down 0.75 | 0.274 (20/73) | +0.205 | B3 FAIL |
   | JPEG 60 | – | +0.096 | passes, borderline |
   | JPEG 80 | – | +0.041 | passes |

   All four AUC hypotheses (Q1–Q4) reject AUC = 0.5 (Holm p 0.002): the signal exists but does not survive degradation at threshold level.
6. **Decoder generality is one-way.**
   * The 16-channel SD3.5 VAE separates authentic from AI images of every generator (AUC 0.968–0.982).
   * The 4-channel SDXL and PixArt VAEs miss SD3.5 images (AUC 0.79).
   * Result: SD3.5 TPR is 0.15 (5/34) under s_cross, against 1.00 for PixArt.
7. **Unseen generator (FLUX, its own VAE held out)** with the deploy bank:
   * AUC 0.875 [0.821, 0.928] (B4 qualifying passes);
   * but FPR **10/55 = 0.18** at the S-fixed threshold.
   * The held-out FLUX VAE itself reaches AUC 0.930 (diagnostic only).
8. **No added value over CLIP + DINOv2 (post-hoc).**
   * s_cross is weaker than both in every matched condition (0.77–0.86 vs CLIP 0.86–0.98 and DINOv2 0.88–0.90).
   * Adding it to CLIP + DINOv2 leaves the grouped-CV AUC unchanged: 0.9474 → 0.9474.
9. **Root cause.**
   * Reconstruction distance falls for any image with less fine detail. Blur σ 0.8 cuts the median authentic distance to 55% of clean, and down 0.5 to 57%.
   * So degraded authentic photos look "AI-like".
   * Post-hoc, the clean distance correlates with independent sharpness measures within each class (Spearman with hf_ratio 0.39 / 0.46; with the noise estimate 0.39 / 0.55).
10. **Not produced: the exploratory TGIF local-map stage (design item E11).**
    * It was **never implemented** in the delivered package, in v1 or v2. This is my omission; I did not flag it in the delivery reports.
    * No criterion depends on it.

---

## 1. Technical verification

| Check | Result |
|---|---|
| Config | `config.json` = frozen v2 `resources/config.json`; sha `8e0b448a2068b778015926e507133171451c67dd283424d0628541b7f033c272`; erratum block present (`supersedes_config_sha256` cbdceb60…) |
| v1 preserved | `config_v1_frozen.json` hashes to `cbdceb60…` (text-mode hash, as the package checks it; the file has CRLF line endings on this Windows checkout); v1 package `93853f5c…` and notebook `06bb9b2d…` unchanged |
| Package | `f834a6c646339884a6038a4bd3bc978f49580c2946aa7064e0b4dd46e7b9ff3a`, version `phase2_r3d10b_t4_v2_erratum1`; `laptop_dryrun: false` |
| Freeze | sha `6020807b1e2417d6e05b04a95b289b30a65c33e9a7922b40fca0aa3272e2e0eb`; locked 2026-11-29 09:14:09 UTC; 357 S score files, no extra files, S_results and verdict hashes verify; embedded freeze identical |
| Real checks (mandatory before scoring) | table below; `all_ok: true` |
| Models | `models.json` weight hashes = real-check weight hashes = report |
| Completeness | real checks, S (scores, results, freeze, verdict), C (84 score files = 28 × 3), X (220 = 55 × 4 including the held-out FLUX VAE), report. **E (TGIF) not produced: never implemented** |
| Incoming folder untouched | hash-identical to the pre-review snapshot |

**Real decoder checks** (one real photo, 256 × 256 crop, `f2_sources/000000279078.jpg`):

| Decoder | Finite | PSNR (dB, ≥ 18) | LPIPS layer-2 mean | Weights sha256 | Pinned hash checked |
|---|---|---|---|---|---|
| sdxl_vae | yes | 24.73 | 0.0367 | `1598f3d2…2341` | **yes** (matches the config pin) |
| pixart_sigma_vae | yes | 24.75 | 0.0371 | `1b909373…ace2c` | **yes** |
| sd35_medium_vae | yes | 28.70 | 0.0208 | `8f53304a…09dc` | no pin in the config (recorded only) |
| flux1_vae (held out) | yes | 30.05 | 0.0137 | `f5b59a26…d40a3` | no pin in the config (recorded only) |

The decoder revisions match the config's pinned revisions.

### 1.1 Independent reproduction (`reproduce_r3d10b.py`)

| What | Result |
|---|---|
| Photo partition from the stored manifests | S 119 (PixArt 39, SD3.5 34, SDXL 46), C 28, X 55 |
| s_cross / s_deploy / individual-decoder scores; grouped 5-fold sha256 cross-fit; finite-sample threshold rule (k = ⌊αn⌋, τ = nextafter(s₍ₖ₊₁₎), ties never flagged) | S: **0 mismatches** (383 values) |
| C/X thresholds fitted on all S clean authentic scores (α 0.05 and 0.10) | **bit-exact** |
| C with the S-fixed thresholds | **0 mismatches** (328 values) |
| X (deploy bank without the FLUX VAE; FLUX-VAE diagnostic) | **0 mismatches** |
| B1–B5, verdict, Holm Q1–Q4, B4 | identical |

---

## 2. Frozen criteria (erratum E1; primary α 0.05)

| Criterion | Requirement | Value | Result |
|---|---|---|---|
| **B1** clean, s_cross, PixArt + SD3.5 (73 photos) | AUC ≥ 0.75, CI low ≥ 0.65, TPR ≥ 0.40, FPR ≤ 0.10 | 0.812 [0.755, 0.871]; TPR 0.603 (44/73) [0.488, 0.707]; **FPR 0.068 (5/73) [0.030, 0.151]** | **PASS** |
| B1 numbers with s_deploy (known decoders) | same | 0.973 [0.945, 0.994]; TPR 0.932 (68/73); FPR 0.096 (7/73) [0.047, 0.185] | passes (known-decoder family only) |
| **B2** equal blur σ 0.4 | AUC ≥ 0.70, CI low ≥ 0.60, FPR increase ≤ 0.10 | 0.810 [0.754, 0.868]; FPR 5/73, +0.000 | pass |
| **B2** equal blur σ 0.8 | same | 0.735 [0.683, 0.790]; **FPR 33/73 = 0.452, +0.384** | **FAIL** |
| **B3** JPEG 80 | AUC ≥ 0.65, CI low ≥ 0.55, FPR increase ≤ 0.10 | 0.766 [0.715, 0.823]; FPR 8/73, +0.041 | pass |
| **B3** JPEG 60 | same | 0.724 [0.676, 0.780]; FPR 12/73, +0.096 | pass (margin 0.004) |
| **B3** down 0.75 | same | 0.773 [0.718, 0.833]; **FPR 20/73, +0.205** | **FAIL** |
| **B3** down 0.5 | same | 0.733 [0.684, 0.787]; **FPR 30/73, +0.342** | **FAIL** |
| **B4** (qualifying) FLUX, s_deploy without the FLUX VAE | AUC ≥ 0.70 | 0.875 [0.821, 0.928] | pass |
| **B5** (qualifying) | within-class Spearman with CLIP-F2 / DINOv2-F2 ≤ 0.5 | authentic 0.43 / 0.02; AI 0.30 / 0.40 | pass |
| Q1–Q4 (Holm over 4) | AUC > 0.5 for clean, blur 0.8, JPEG 60, FLUX | each p 0.0005 → Holm 0.002 | all rejected |

**Verdict rules:**
* SUPPORTED needs B1, B2 and B3.
* PARTIAL needs B1 and B2.
* KNOWN-DECODER ONLY needs B1 to fail with s_deploy meeting it.
* Since B2 fails, the verdict is **NOT SUPPORTED**.

**α 0.10 diagnostic (original v1 point; never a criterion):**

| Score | TPR | FPR |
|---|---|---|
| s_cross | 0.658 | **0.110 (8/73)** |
| s_deploy | 0.959 | 0.123 (9/73) |

* Blur 0.8: FPR 36/73 (+0.384). Down 0.5: 37/73 (+0.397).
* So v1 would have failed B1's FPR clause and B2/B3, and reached the same overall verdict.
* The erratum changed B1's outcome but not the verdict.

---

## 3. Cross-decoder reconstruction performance

**Individual decoders** (clean A1 vs F_e1 AUC). Figure: `r3d10b_decoder_matrix.png`.

| Decoder ↓ / generator → | SDXL images (downscaled; diagnostic) | PixArt-Σ images | SD3.5 images |
|---|---|---|---|
| SDXL VAE (4-ch) | 0.936 (own) | 0.995 | **0.791** |
| PixArt VAE (4-ch) | 0.936 | 0.996 (own) | **0.787** |
| SD3.5 VAE (16-ch) | 0.976 | 0.982 | 0.968 (own) |

**s_cross by generator** (bank minus the generator's own decoder; α 0.05):

| Generator | AUC | TPR | FPR |
|---|---|---|---|
| PixArt | 0.982 | **1.00 (39/39)** | 0.128 (5/39) |
| SD3.5 | 0.789 | **0.147 (5/34)** | 0.00 (0/34) |
| SDXL (separate; images downscaled ×0.49–0.63) | 0.976 | 0.826 | 0.022 |
| SDXL native PNG (diagnostic) | 0.989 | 0.913 | 0.022 |

**Reading:**
* **Generality is asymmetric.** A 16-channel VAE reconstructs 4-channel-generated images well, but the reverse fails.
* **Most of B1's aggregate performance comes from PixArt.**
* **Attribution is at chance.** Picking the bank decoder with the smallest distance identifies the true generator's decoder for only 28.6% of AI images (3 decoders, chance 33%).
* **Circularity sanity check:**
  * own decoder vs its own VAE reconstruction (A1 vs V): AUC 0.951. This is trivially separable by construction and is never used as evidence.
  * cross-decoder A1 vs V: 0.678. A non-own decoder sees only part of another decoder's trace, consistent with R3-D9 (0.58–0.67).

---

## 4. JPEG, blur, resize and unseen-generator robustness

**Authentic score shift**, PixArt + SD3.5 (73 photos), primary cross-fit thresholds. Distance = LPIPS layer-2 to the best non-own reconstruction.

| Condition | Median authentic distance | Median AI distance | Authentic flagged | AI flagged | AUC |
|---|---|---|---|---|---|
| clean | 0.0319 | 0.0121 | 5 | 44 | 0.812 |
| blur 0.4 | 0.0317 | 0.0122 | 5 | 42 | 0.810 |
| **blur 0.8** | **0.0179** | 0.0067 | **33** | 55 | 0.735 |
| JPEG 80 | 0.0311 | 0.0135 | 8 | 38 | 0.766 |
| JPEG 60 | 0.0286 | 0.0135 | 12 | 40 | 0.724 |
| down 0.75 | 0.0240 | 0.0077 | 20 | 50 | 0.773 |
| **down 0.5** | **0.0175** | 0.0064 | **30** | 54 | 0.733 |

Figures: `r3d10b_conditions.png` and `r3d10b_distance_shift.png`.

* **Both classes move together.** Smoothing and downscaling remove fine detail from both classes, and both distances drop.
* **Ranking survives, thresholds do not.** The ranking partly survives (AUC 0.73–0.77), but a threshold fitted on clean authentic photos is crossed by 27–45% of degraded authentic photos.
* **JPEG behaves differently.** It adds block artefacts that the decoders do not reproduce, so it slightly raises AI distances. JPEG 60 nearly fails.

**Unseen generator (FLUX, 55 photos):**
* the deploy bank without the FLUX VAE gives AUC 0.875, TPR 0.745 (41/55) and FPR 0.182 (10/55) [0.102, 0.303] at the S-fixed α 0.05 threshold;
* the α 0.10 diagnostic gives FPR 13/55;
* the FLUX VAE alone reaches AUC 0.930 (diagnostic, no threshold).

**Validation second look (28 photos; 18 PixArt + SD3.5):**

| Condition | AUC | TPR | FPR |
|---|---|---|---|
| clean | 0.821 [0.707, 0.935] | 0.611 | **0.167 (3/18)** [0.058, 0.392] |
| blur 0.8 | – | – | 10/18 |
| down 0.5 | – | – | 10/18 |

* The clean FPR at the S-fixed threshold exceeds 0.10. With 18 photos the interval is wide, but the direction matches FLUX: **thresholds fitted on the 119 training photos give more false positives on new photos.**

---

## 5. Decoder dependence, smoothness shortcut and circularity

* **Decoder dependence.**
  * Performance depends strongly on which decoders are in the bank (§3).
  * The known-decoder s_deploy (AUC 0.973) is far above the cross-decoder s_cross (0.812).
  * Most of that gap comes from SD3.5 images, which only the SD3.5 VAE reconstructs well.
  * Known-decoder numbers are not evidence of general capability.
* **Smoothness shortcut (post-hoc).** Spearman correlation of the clean reconstruction distance with the AAWF-F1 sharpness measurements of the same photos, within class:

  | Measurement | Authentic | AI |
  |---|---|---|
  | hf_ratio | 0.39 | 0.46 |
  | noise σ (Immerkær) | 0.39 | 0.55 |
  | log Laplacian variance | 0.24 | 0.35 |
  | DCT zero-AC fraction | −0.30 | −0.47 |

  * The distance partly measures **how much fine detail an image has**.
  * F2 images are smoother than their authentic photos; this is the F2 gate failure, hf_ratio. So part of the clean AUC is the same smoothness cue the gate flags.
  * The **equal-blur control** confirms it. Blurring both classes identically by σ 0.8 moves 28 additional authentic photos over the threshold.
  * Per the config, equal blur is a processing control, not proof of smoothness independence.
* **Circularity.**
  * The primary score never uses the generator's own decoder (s_cross), and own-decoder results are diagnostic only.
  * The large own-decoder A1-vs-V AUC (0.95) is by construction and is not evidence.
  * The thresholds for C and X come from S only, fixed before the freeze, and were reproduced bit-exactly.

---

## 6. Complementarity with CLIP and DINOv2 (exploratory, post-hoc)

AUC on matched images under the AAWF-F1 conditions, PixArt + SD3.5 + SDXL A vs F (CLIP and DINOv2: F1 out-of-fold seed 0):

| Condition | s_cross | CLIP-F2 | DINOv2-F2 |
|---|---|---|---|
| clean | 0.858 | 0.978 | 0.901 |
| blur 0.4 | 0.854 | 0.977 | 0.898 |
| blur 0.8 | 0.806 | 0.865 | 0.892 |
| JPEG 80 / 60 | 0.803 / 0.774 | 0.957 / 0.947 | 0.891 / 0.885 |
| down 0.75 / 0.5 | 0.833 / 0.798 | 0.933 / 0.919 | 0.896 / 0.899 |

* **Correlation with the existing detectors (B5).** Within-class correlation is low to moderate (authentic: 0.43 with CLIP, 0.02 with DINOv2), so the signal is not a copy of either detector.
* **No added value.** Adding s_cross to a grouped-CV logistic fusion of CLIP + DINOv2 changes AUC from 0.9474 to 0.9474.
* **Conclusion:** no complementary usefulness is shown. Per the config, the score is not integrated into AAWF.

---

## 7. Scientific verdict and what may be claimed

* **Verdict:** **NOT SUPPORTED** (B1 pass; B2 and B3 fail). Exploratory, development data.
* **May be claimed (exploratory):**
  * a training-free, cross-decoder reconstruction distance separates clean AI images from authentic ones (AUC 0.81; 0.88 on unseen FLUX), with every AUC hypothesis rejected after Holm;
  * the 16-channel SD3.5 VAE is a markedly more general reconstruction reference than the 4-channel VAEs.
* **May not be claimed:**
  * robustness to blur, downscaling or (fully) JPEG;
  * a controlled false-positive rate on new photos (validation 3/18 and FLUX 10/55 at a 5% training target);
  * complementarity with CLIP and DINOv2;
  * decoder-independent detection;
  * any partial-edit or local-map result (the TGIF stage was not run).
