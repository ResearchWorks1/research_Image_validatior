# R3-D10-a: low-level forensic trace investigation (CPU only, existing images). DESIGN v2: criteria for review

* **Status:** APPROVED IN PRINCIPLE (2026-11-26) with corrections. **This v2 adds the exact numerical L1–L8 criteria, the four hypotheses and the verdict rules for your approval.** Nothing is frozen, implemented or executed yet. v1 is kept as `PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN_v1.md`.
* **Priority:** **supporting investigation** for AAWF. It looks for additional forensic signals; AAWF-F1 is primary.
* **Independent of AAWF-F1:** separate directory (`experiments/r3d10a/`), package, notebook, Drive folder (`phase2_store/r3d10a_lowlevel/`) and verdict.
* **Unchanged:** CP2 NOT APPROVED; Phase 3 NOT APPROVED; F2 gate 0.65 unchanged; no new images; no VAE or generator is run.
* The AEROBLADE-style follow-up is described separately for later approval: `docs/PHASE2_R3D10B_AEROBLADE_NOTE.md`.

**Overriding rule: no trace is called generally useful because it separates the training classes.** Usefulness requires the matched-history, smoothness, kernel, lattice, null, transfer and decoder tests below.

## 1. Questions
1. Does a low-level VAE-decoder trace exist under **matched JPEG history**?
2. Is it more than smoothness?
3. Does it survive our JPEG view pipeline and the approved degradations?
4. Does it transfer to **fully generated** F2 images?
5. Is it decoder- or family-specific?
6. Does the evidence justify a trainable CNN or the AEROBLADE-style follow-up?

## 2. Data (existing; inventory `reports/R3D10_AAWF_F1_AVAILABILITY.md`)
**Photo sets:**

| Set | Photos | Role |
|---|---|---|
| S | 119 (SDXL 46, PixArt 39, SD3.5 34) | everything learned and every criterion (source-grouped nested CV) |
| C | 28 | **exploratory second look only** (seen in R3-D9) |
| X | FLUX 55 | exploratory |
| T | 28 | **untouched** (guard) |
| TGIF | sd2-fr / sd2-sp, ≤ 40 each, training split | exploratory local module only. **SDXL-fr and PS-sp never used** |

**Image types:**

| Type | Definition |
|---|---|
| A | original COCO JPEG |
| A1 | E1(dec A): the source's own quantisation tables, computed in memory |
| V | VAE reconstruction (E1) |
| Vp | VAE reconstruction (lossless PNG) |
| F_e1 | F2 image, E1 JPEG |
| F_master | F2 image at the source geometry, PNG |
| F_native | F2 image at native resolution, PNG |

**Documented limitations (corrections 2 and 3):**
* **No lossless authentic image exists.** Every comparison with a PNG (Vp, F_master, F_native) is **diagnostic only** (level L0, M10, and F_native rows).
* **SDXL F2 was downscaled** from 1024–1088 px to the source size (×0.488–0.625, INTER_AREA). Its F_e1 and F_master carry a **resampled** decoder trace.
  * SDXL is **reported separately everywhere** and excluded from the transfer criterion.
  * SDXL F_native (unresampled) is a diagnostic only, because it is lossless and has a different size.
  * PixArt, SD3.5 and FLUX F2 are native resolution (crop only).

## 3. Features (fixed operators; no data-learned preprocessing)
* **Crops:** native resolution, **4 crops of 256 × 256 per image**. Positions come from `rng(seed_of('r3d10a', group, seed))`, so they are identical for every type of a photo. Seeds 0, 1 and 2.
* **Channels:** Y (BT.601) plus RGB where stated.

| Family | Definition | Dim. |
|---|---|---|
| **R1** noise residual | 3 fixed SRM kernels (1st-order horizontal/vertical, 2nd-order, 3 × 3 KV); per channel: variance, skewness, kurtosis; cross-channel residual correlations (R–G, G–B) | 30 |
| **R2** co-occurrence | residual of the 2nd-order kernel, quantised (q = 1), truncated (T = 2); horizontal + vertical 3rd-order co-occurrences, sign-symmetrised; normalised histograms | 50 |
| **S1** NPR-style | d = x − NN_up(NN_down(x, 2)) at block phases (0,0) and (1,1); moments (4), 16-bin histogram on fixed edges [−8, 8], phase-ratio statistics | 40 |
| **F1** residual spectrum | log power of the R1 2nd-order residual, azimuthal average (32 radial bins on fixed edges); peak ratios at 1/2 and 1/4 cycles per pixel (horizontal, vertical, diagonal). **Period 8 is excluded** | 40 |
| **T1** local texture | 32 × 32 patches: residual energy and NPR magnitude; across-patch CV and IQR; rich/poor contrast = ratio of residual statistics between the top and bottom terciles of patch gradient energy (tercile computed within the image) | 20 |
| **D8** (diagnostic only) | 8 × 8 block-DCT statistics, period-8 spectral peaks, blockiness | 30 |

**Primary model "LL"** = R1 + R2 + S1 + F1 + T1 (180 dimensions). **D8 is never part of a claim** (correction 4).

**Learning (correction 6).** All of the following are fitted **inside the source-grouped training folds**, with outer GroupKFold(5) and inner GroupKFold(4):
* StandardScaler;
* LogisticRegression (`class_weight='balanced'`, max_iter 5000), C ∈ {0.01, 0.1, 1, 10} chosen by inner grouped CV.

There is **no data-driven feature selection.** Histogram edges, kernels and bins are fixed a priori, and terciles are computed within each image. A secondary HistGradientBoosting model (defaults) is descriptive only.

**Scores:** image score = mean logit over the 4 crops. The crop-level AUC is reported to show whether a patch model would have a local signal.

## 4. Processing levels and the symmetric smoothness control
| Level | Processing (identical for every type of a photo) | Comparisons |
|---|---|---|
| **L0** | as stored | A vs Vp; A vs F_master; A1 vs Vp: **diagnostic only** |
| **L1 (primary)** | matched E1 (A1, V, F_e1) | **A1 vs V**; A1 vs F_e1 (per generator) |
| **L1-S** symmetric smoothness matching | see §4.1 | **S_A vs S_V**; kernel control |
| **L2** | R3-D9 Vn: native 224 crop + JPEG q U[70, 95] (draws per photo) | A1 vs V; A1 vs F_e1 |
| **L2g** | R3-D9 Vg: 512 tile (resampled) + JPEG q U[70, 95] | same (reported) |
| **L3** | approved condition, then Vn | A1 vs V; A1 vs F_e1; FPR on A1~cond |

**L3 conditions:** blur0.4, blur0.8, jpeg60, jpeg80, down0.5, down0.75, noise2, noise4.
* Definitions are identical to AAWF-F1 §2.2.
* **Noise:** σ in grey levels on the 0–255 scale; per-pixel, per-channel i.i.d. Gaussian; rint and clip to [0, 255]; `default_rng(seed_of('r3d10a_noise', group, condition, seed))`, giving **the same noise field for all types of a photo**; applied to both classes. Exploratory only (Decision 3).
* **Reserved conditions are refused.**

### 4.1 Symmetric smoothness matching (correction 5)
A one-sided version (blurring only the authentic image) would mark one class with a processing step. The design therefore treats both sides the same way.

1. **Common target.** For each photo: h* = min(hf_ratio(dec A1), hf_ratio(dec V)) × 0.95. hf_ratio is the R3-D9 probe statistic, computed on the full image.
2. **Both sides are blurred:**
   * S_A = E1(blur(dec A, σ_A));
   * S_V = E1(blur(Vp, σ_V)).

   σ_A and σ_V are the smallest values on the grid {0.30, 0.35, …, 0.80} for which hf_ratio ≤ h*.

   * **Both classes receive Gaussian blur (σ ≥ 0.30) and the same E1 re-encoding**, so neither class alone carries a blur or encoding step.
   * Photos that cannot reach h* within σ ≤ 0.80 on either side are excluded from L1-S and counted.
3. **Kernel control** (does the blur strength itself leak the class?):
   * K_A = E1(blur(dec A, σ_A)) vs K_A' = E1(blur(dec A, σ_V)): same authentic source, only the σ differs.
   * If LL separates K_A from K_A' (M2c AUC > 0.60), then blur-strength differences are detectable, and L1-S is reported as **inconclusive** rather than passed.
   * The σ_A and σ_V distributions and their difference are reported.
4. **Models:**
   * **M2a:** the L1 A1-vs-V model applied to (S_A, S_V). Does the original trace detector depend on smoothness?
   * **M2b:** an LL model trained and tested on (S_A, S_V) in grouped nested folds. Does a non-smoothness trace exist?

## 5. Experimental matrix (crop seeds 0–2 unless stated)
| # | Train (S, nested out-of-fold) | Test | Level | Purpose |
|---|---|---|---|---|
| M1 | A1 vs V | A1 vs V | L1 | trace existence |
| M2a | A1 vs V (M1) | S_A vs S_V | L1-S | detector's smoothness dependence |
| M2b | S_A vs S_V | S_A vs S_V | L1-S | non-smoothness trace |
| M2c | K_A vs K_A' | same | L1-S | kernel-strength control |
| M3 | A1 vs V (M1) | A1~blur0.8 vs A1 at τ | L1 | blur false-positive shift |
| M4 | A1 vs V at L2 (and L2g) | A1 vs V | L2, L2g | survival |
| M5 | A1 vs V | A1 vs F_e1 per generator: PixArt + SD3.5 (criterion), SDXL (reported, "resampled"), SDXL F_native (diagnostic) | L1, L2 | **transfer to fully generated images** |
| M6 | A1 vs V on 2 decoders | held-out decoder: A1 vs V and A1 vs F_e1; full 3 × 3 matrix | L1 | decoder generalisation |
| M6f | A1 vs V on one architecture family | the other family (4-channel SDXL + PixArt ↔ 16-channel SD3.5) | L1 | **family generalisation** (correction 8) |
| M7 | A1 vs V at L2 | each L3 condition | L3 | robustness |
| M8 | M1 with labels swapped **within photo** (A1 ↔ V roles, independently per photo, p = 0.5); grouping and folds unchanged; 200 permutations | same | L1 | **grouped permutation null** (correction 7) |
| M9 | each family alone | A1 vs V; S_A vs S_V | L1, L1-S | descriptive attribution |
| M10 | A vs Vp; A vs F_master; A1 vs Vp | same | L0 | diagnostic (lossless) |
| M11 | A1 vs F_e1 (low-level F2 model) | A1 vs V; S_A vs S_V; M3-type blur shift | L1 | is F2 low-level separation smoothness? |
| M12 | — | \|A1 − V\| and LL crop scores by texture tercile | L1 | where the trace lives (descriptive) |
| E-C | frozen models | C 28 | as M1, M2a, M4, M5, M7 | **exploratory second look** |
| E-X | frozen models | FLUX 55: A1 vs V_flux; A1 vs F_e1 | L1, L2 | exploratory |
| E-T | frozen M1, M5 | TGIF sd2-fr / sd2-sp: global score; T1/LL **inside vs outside the mask** per image | native | exploratory, isolated |

**Bootstrap:** by photo (all types, crops and conditions of a photo resampled together), B = 2000, seed 0, percentile 95% CI; paired across models.

**Freeze order:** S analyses (M1–M12) → write-once freeze (models, τ = 95th percentile of the inner out-of-fold A1 scores, config, S results hash) → C → X → TGIF.

## 6. Exact acceptance criteria (for approval; S nested out-of-fold; **every crop seed 0, 1, 2 must pass**)
CI = photo bootstrap 95% CI. τ = 5% out-of-fold FPR operating point on A1 (inner folds).

| ID | Criterion | Exact rule |
|---|---|---|
| **L1** | trace exists under matched history | M1 AUC ≥ **0.75** and CI lower ≥ **0.65** |
| **L2** | not smoothness (symmetric control) | M2b AUC ≥ **0.70** and CI lower ≥ **0.55**; **and** M2a AUC ≥ **0.60**; **and** M3 FPR increase (A1~blur0.8 vs A1, at τ) ≤ **0.10**; **and** M2c (kernel control) AUC ≤ **0.60**. If M2c > 0.60, L2 = INCONCLUSIVE (counted as not passed). At least **80** of 119 photos must be matchable (§4.1), otherwise L2 = INCONCLUSIVE |
| **L3** | survives the JPEG view pipeline | M4 at L2 (Vn): AUC ≥ **0.70** and CI lower ≥ **0.55**. L2g is reported |
| **L4** | transfers to fully generated images (PixArt + SD3.5, 73 photos) | M5 at L1: A1 vs F_e1 AUC ≥ **0.75** and CI lower ≥ **0.60**; and TPR at τ ≥ **0.40**. SDXL is reported separately, never required |
| **L5** | decoder and family generalisation | M6: held-out-decoder A1-vs-V AUC ≥ **0.65** for **each** of SDXL, PixArt and SD3.5; **and** M6f: both family directions AUC ≥ **0.60** |
| **L6** | robust to approved degradations | M7: for each of the 8 L3 conditions, A1-vs-V AUC ≥ **0.65**, FPR increase on A1~cond ≤ **0.10**, and absolute FPR ≤ **0.15** |
| **L7** | beats the grouped null | M1 observed AUC > the **99th percentile** of the 200 M8 permutation AUCs (empirical p ≤ 0.01) |
| **L8** | not a JPEG-lattice artefact | at L1: AUC(D8 alone) − AUC(LL) ≤ **0.05** |

### 6.1 Hypotheses (one-sided; Holm–Bonferroni over 4, α = 0.05)
**p-values:** paired photo bootstrap, p = (1 + #{b : AUC_b ≤ 0.5}) / (B + 1); **p = the maximum over crop seeds.**

| ID | Hypothesis |
|---|---|
| T1 | M1 AUC (A1 vs V, L1) > 0.5 |
| T2 | M2b AUC (S_A vs S_V) > 0.5 |
| T3 | M5 AUC (A1 vs F_e1, PixArt + SD3.5, L1) > 0.5 |
| T4 | M4 AUC (A1 vs V, Vn view) > 0.5 |

### 6.2 Verdict rules (applied in order)
1. **TRACE SUPPORTED (pilot level):** L1, L2, L3, L4, L7 and L8 pass. L5 and L6 are reported as qualifiers, with failures named.
2. **TRACE PARTIAL:** L1, L2, L7 and L8 pass; L3 and/or L4 fail (named).
3. **TRACE NOT SUPPORTED:** otherwise. Mandatory sub-labels:
   * **SMOOTHNESS-CONFOUNDED** if L1 passes and L2 fails;
   * **JPEG-CONFOUNDED** if L8 fails;
   * **INCONCLUSIVE CONTROL** if L2 is inconclusive.

No verdict states that a trace is generally useful, approves a CNN, CP2 or Phase 3, or changes the F2 gate.

### 6.3 What the verdict justifies (input to your later decisions; nothing automatic)
| Verdict | Follow-up that becomes scientifically justified (each needs separate approval) |
|---|---|
| SUPPORTED, with L5 passing | **D10-c** trainable patch CNN (NPR-style or Rajan ResNet-50) |
| SUPPORTED or PARTIAL, with L5 failing (decoder-specific) | **D10-b** AEROBLADE-style known-decoder indicator (`PHASE2_R3D10B_AEROBLADE_NOTE.md`) |
| PARTIAL with L3 failing (JPEG-fragile) | D10-b first (native resolution), and a CNN only as a quality-gated AAWF branch |
| PARTIAL with L4 failing | a VAE-passage ("laundering / full-regeneration") indicator, not a full-generation detector |
| NOT SUPPORTED, SMOOTHNESS-CONFOUNDED | no low-level CNN on these data (it would re-learn the shortcut) |
| NOT SUPPORTED with T1 rejected | weak trace: D10-b as the cheapest direct test |
| T1 not rejected | stop low-level work on these data |

Any justified low-level signal would enter AAWF-F2 as an additional branch with its own reliability row. It would never replace the robust branch.

## 7. Safeguards (corrections 1–12)
1. Matched E1 history is primary.
2. Lossless comparisons are diagnostic.
3. SDXL is separate, with its downscaling documented.
4. D8 (period 8) is diagnostic.
5. Symmetric smoothness matching plus the kernel control.
6. All learning happens inside grouped folds; no data-driven feature selection.
7. Grouped permutation (within-photo label swap) and photo bootstrap.
8. Decoder and family generalisation are reported and criterion-bound.
9. Transfer to fully generated images is criterion-bound.
10. TGIF sd2 is exploratory and isolated.
11. SDXL-fr and PS-sp are never used.
12. Numbers are fixed here before the freeze.

**Also:**
* test candidates guarded; reserved conditions refused;
* write-once freeze before C, X and TGIF;
* input checksums;
* R3-D9 and all evidence read-only;
* outputs only in `r3d10a_lowlevel/`.

## 8. Runtime and storage (estimates; Colab CPU)
| Part | Estimate |
|---|---|
| Features S: L0/L1 types (A, A1, V, Vp, F_e1, F_master, F_native) + S_A, S_V, K_A, K_A' + A1~blur0.8 (12 types) × 4 crops × 3 seeds, plus L2 / L2g / L3 renderings for A1, V, F_e1 (3 types × 10 settings × 3 seeds); about 16 k image-level extractions × 0.1–0.2 s | 30–55 min |
| σ search for matching (up to 11 blur + hf evaluations per photo side) | 5–10 min |
| C and X | 20–35 min |
| Models: nested CV for about 20 model families, plus 200 grouped permutations × 3 seeds | 15–30 min |
| TGIF module | 10–20 min |
| **Total (resumable)** | **about 1.5–2.5 h** |

| Resource | Estimate |
|---|---|
| RAM | < 3 GB |
| Drive | 60–120 MB |
| VM disk | about 1.5 GB |
| GPU | none |
| Laptop | automated tests and a 10-photo pseudo-split smoke run only |

## 9. Expected outcomes and limitations
**Prior:**
* a moderate trace at L1 (AUC 0.65–0.85);
* substantial attenuation at L2;
* SD3.5 differs from the 4-channel decoders;
* L2 is the main risk.

**Limitations:**
* **Small data:** 119 training photos; C already seen.
* **No lossless authentic images.**
* **Handcrafted features are a lower bound** for what a CNN could learn.
* **Smoothness matching** uses one statistic (hf_ratio).
* **SDXL transfer** is resampling-confounded.
* **Thresholds are pilot-level.**

## 10. Literature
As in v1 §11 (`PHASE2_R3D10_LOW_LEVEL_TRACE_DESIGN_v1.md`): Rajan et al. ICLR 2025; Ricker et al. (AEROBLADE) CVPR 2024; Tan et al. (NPR) CVPR 2024; Corvi et al. ICASSP 2023; Zhong et al. (PatchCraft); Cozzolino et al. (ZED) ECCV 2024; Grommelt et al. ECCV-W 2024; Fridrich & Kodovský TIFS 2012; Popescu & Farid TSP 2005; Durall et al. CVPR 2020; Frank et al. ICML 2020.

## 11. Final corrections (2026-11-26) and frozen implementation
Approved for implementation with these clarifications. Frozen config: `experiments/r3d10a/aawf_r3d10a/resources/config.json`, sha256 `cfe1475519ae354394e5ba03e173980306855b5b33c4bcdc88fb87d90bc3fbc0`.

**Criteria clarifications:**
* **L4:** adds absolute FPR (A1 at τ) ≤ 0.10. SDXL is reported separately, and the reason is documented in the config: F2 downscaled ×0.488–0.625, so the trace is resampled.
* **L5 / L6:** if either fails, a SUPPORTED or PARTIAL verdict carries the qualifier **DECODER-DEPENDENT** and/or **DEGRADATION-SENSITIVE**.
* **L7:**
  * **999** grouped permutations: the A1/V labels are swapped within a photo, independently with p = 0.5; grouping and folds are unchanged.
  * Finite-sample p = (1 + #{null ≥ observed}) / 1000, resolution 0.001.
  * For feasibility, the statistic and the null use the same procedure: grouped 5-fold out-of-fold AUC with C fixed to M1's modal C. A fully nested null would cost about 3 h of CPU.
* **L8:** period-8 results are **diagnostic evidence only, never proof of JPEG independence**.
* **L2:** the report gives matched and unmatched counts, the per-generator matching rate, the unmatched photo IDs, a selection-bias comparison (hf of matched vs unmatched) and the σ_A / σ_V distributions.

**Overriding rule:** a detected low-level trace does **not** automatically justify a production CNN. That sentence is printed in every verdict.

**Implementation correction found in testing:**
* F1 (and D8's spectral peaks) were first computed on the separable KV residual. Its frequency response is zero on the horizontal and vertical frequency axes, so axis peaks at 1/2, 1/4 and 1/8 cycles/pixel would always have been nulled.
* Now: the 4-neighbour Laplacian (2nd-order) residual, which matches "2nd-order residual" in v2 §3. A unit test checks that a period-2 pattern raises the 1/2 peak.

**Exact feature dimensions:** R1 30, R2 39, S1 30, F1 38, T1 15 (LL = 152); D8 33.
