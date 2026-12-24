# Dataset shortcut investigation: smoothness-matched dataset pilot (DESIGN-ONLY PROPOSAL)

**Version 1, 2026-11-29. Proposal for your review.**
* **Nothing has been run. No images have been generated.** No data have been analysed for this proposal.
* The F2 dataset shortcut gate stays at **0.65** and is not reinterpreted.
* CP2 is not approved, Phase 3 is not approved, and no Tier B images exist.
* The 28 test candidates, the 28 validation photos (C), FLUX (X) and the Tier B source pool are **not used** by any stage below.

---

## 1. Problem and question

* **The confound.** F2 images are smoother than their own source photos. The matched-policy probe separates them at **0.8345 [0.797, 0.871]**, driven by `hf_ratio` and sharpness. SDXL is the strongest case (≥ 0.88 under every R3-D8 treatment).
* **It affects every detector result.** Every detector trained or evaluated on these data may partly use "less fine detail = AI". That is the common failure mechanism M1 in `results/reports/PHASE2_CONSOLIDATED_RESEARCH_REPORT.md` §4.2.
* **Central open question.** How much of the clean-condition separation (fusion AUC ≈ 0.95) is generator evidence and how much is smoothness?
* **What has been ruled out.** R3-D8 showed that class-independent *processing* cannot bring the probe to the gate without destroying forensic evidence.
* **What remains.** Change *which* images are compared, not *what is done* to them.

**Pilot question.**
* **Q-S1:** if AI and authentic images are matched on low-level smoothness by **selection** (no pixel processing), does the shortcut probe approach ≤ 0.65?
* **Q-S2:** do the existing frozen detectors keep their separation on the matched data?

## 2. Design principles: how the pilot avoids new shortcuts, semantic changes and forensic erasure

| Risk | Safeguard |
|---|---|
| **New processing artefacts become a label cue** (the R3-D8 failure mode) | **No class-dependent pixel processing.** Generated images receive exactly the F2 pipeline: source size, the source photo's own JPEG quantisation tables, identical encoding. Matching happens only by *selecting* among unprocessed candidates or by *subsampling* existing images |
| **Selection creates a different separable cue** | Selection uses only a pre-registered **matching family** of smoothness statistics: `hf_ratio`, `log_lap_var`, `log_tenengrad`. Shortcut evaluation then uses (a) the full frozen 10-statistic gate probe **and** (b) **held-out statistic families never used for matching**: MSCN statistics, DCT statistics, blockiness, resampling peaks, colour. A **selection probe** (selected vs unselected AI candidates on the non-matching features) must stay ≤ 0.60 |
| **Circularity** (matching on the probe's own features makes the probe pass by construction) | The gate is reported, but Q-S1 is judged on the held-out families and on the per-generator probe CIs, and circularity is stated explicitly in the report. The gate value on matched data is **indicative only** |
| **Adversarial selection against the detectors under test** | Selection **never** uses CLIP, DINOv2, fusion, residual-trace or reconstruction scores |
| **Semantic drift** | Same caption (the same COCO caption index as F2), same size, same generator configuration. Report CLIP image–caption similarity for selected vs unselected candidates (selected median ≥ unselected median − 0.01) and the COCO category distribution. Selected images are listed for visual QC |
| **Erasing genuine forensic evidence** | No post-processing, so generator and VAE traces are untouched. Diagnostic check: VAE round-trip control, R3-D10-a residual statistics and the R3-D10-b SD3.5-VAE distance distributions of selected vs unselected candidates (descriptive) |
| **Generator coverage hidden by pooling** | Per-generator match rates and per-generator probe CIs, as in R3-D8 A7. A generator that cannot be matched is reported as such, not dropped |
| **Data leakage / protected sets** | Only the 119 development (S) photos are used. They are already development data; C, X, the test candidates and the Tier B pool are excluded and guarded in code |

## 3. Staged design

### Stage S0: observational matching on existing images (no generation; CPU; minutes)

**Inputs** (read-only, hash-verified):
* the 119 S pairs;
* their stored matched-policy probe statistics and 17 measurement features;
* the **stored** out-of-fold predictions of the frozen clean-trained detectors (F1/F2 S `pred`/`zout` files).

**Analyses:**
1. **Discordant-pair analysis** (assumption-light):
   * Take the pairs in which the AI image is *as sharp or sharper* than its own source photo on the matching family.
   * Compute detector AUC and paired accuracy on them vs on concordant pairs.
   * If detection is mostly smoothness, accuracy should collapse on discordant pairs.
2. **Overlap-weighted / caliper matching:**
   * Fit a propensity e(x) = P(AI | matching family), out-of-fold and photo-grouped.
   * Evaluate detector AUC with overlap weights e(1 − e), and on a caliper-matched subset (0.2 SD of logit e).
   * Report the effective sample size.
3. **Held-out shortcut probe** on the matched subset (non-matching families).

**Outputs:** discordant-pair count; matched AUC vs unmatched AUC per detector with photo-bootstrap CIs; effective sample size; held-out probe AUC.

**Limitations:**
* Small, possibly very small, overlap.
* Cross-photo matching does not control content.
* Observational: matching only removes the *measured* smoothness difference.

**Value:** a nearly free first answer to Q-S2 and a sample-size input for S1.

### Stage S1: candidate-selection generation pilot (T4; needs separate approval)

* **Photos:** the 119 S photos (SDXL 46, PixArt 39, SD3.5 34). Each photo already has an F2 image, so comparing F2-original with F2-matched for the **same photo** is a within-photo contrast.
* **Generation:**
  * K = 8 candidates per photo, with seeds `sha256("aawf_smatch|seed|<id>|<gen>|<k>")`;
  * the **identical** F2 configuration: model commit, scheduler, steps, guidance, caption, size, encoding with the source's JPEG tables.
  * All candidates are kept (PNG master + E1 JPEG) for the selection audit.
* **Selection:**
  * Choose the candidate minimising the Mahalanobis distance to **its own source photo** on the matching family (within-pair matching), measured under the gate's `matched` policy.
  * The pre-registered caliper is set from the S0 distribution.
  * Photos with no candidate within the caliper are recorded as unmatched.
* **Optional secondary arm (exploratory):** one alternative generator configuration per generator that plausibly increases detail without post-processing, e.g. more sampling steps, or SDXL generated at the target aspect ratio without the downscale step. It is labelled as a *different generator configuration*, never pooled with the primary arm.
* **Evaluation (on matched pairs only):**
  * the full frozen gate probe, pooled and per generator, with photo-bootstrap CIs (±0.09–0.10 at 34–46 pairs per generator);
  * held-out-family probes; the selection probe; semantics and forensic diagnostics (§2);
  * frozen clean-trained detector AUC and FPR/TPR at the frozen thresholds;
  * F3 models, if approved and frozen first.

**Proposed decision rules** (pre-registered before generation; the pilot is **indicative**, not a gate decision):

| Rule | Condition | Meaning |
|---|---|---|
| R-S1 | pooled held-out-family probe ≤ 0.65 **and** match rate ≥ 70% per generator | "matching by selection is feasible" |
| R-S2 | selection probe ≤ 0.60 **and** semantic and forensic diagnostics within limits | "selection did not create a new cue" |
| R-S3 | detector clean AUC on matched pairs ≥ 0.85 with CI lower ≥ 0.75 | "separation survives smoothness balancing", i.e. evidence of generator signal |
| R-S3′ | matched AUC ≤ 0.70 | "the separation is mostly smoothness". This is a decisive negative for the current detectors |

**Stage S2 (future, separate approval only):** scale the selection method to a matched training set and to Tier B planning. It would be considered only if R-S1 and R-S2 pass.

## 4. Resources (estimates from the Run 3 T4 measurements)

| Stage | Compute | Time | Storage | Notes |
|---|---|---|---|---|
| S0 | laptop CPU | < 30 min | < 10 MB | stored statistics and predictions only |
| S1 generation (K = 8) | Colab T4 | SDXL 46 × 8 × 24.3 s ≈ 2.5 h; SD3.5 34 × 8 × 17.5 s ≈ 1.3 h; PixArt 39 × 8 × 4.4 s ≈ 0.4 h; plus about 0.75 h model loading and QC ≈ **5 h** | about 1.2–1.5 GB (all candidates) | 2 free-Colab sessions, resumable |
| S1 generation (K = 4, reduced) | Colab T4 | ≈ 2.8 h | about 0.7 GB | lower match rate expected |
| S1 statistics + selection | CPU | < 30 min | small | probe statistics on all candidates |
| S1 detector features (selected images, 18 conditions × 3 seeds) | T4 or CPU | about 20–30 min T4, or 2–4 h CPU | about 60 MB | only if R-S3 is evaluated beyond the clean condition |

## 5. Comparison with degradation-aware training (AAWF-F3)

| Aspect | AAWF-F3 (degradation-aware head training) | Smoothness-matched pilot |
|---|---|---|
| Question answered | Can training make detectors **robust to degradations** of authentic photos? | Is the clean separation **generator evidence or smoothness**? Can the **dataset** shortcut be reduced? |
| Acts on | the detector | the data |
| New images | none | S0 none; S1 about 950 candidates |
| Compute | CPU, about 1–3 h Colab (+ laptop dry run) | S0 minutes; S1 about 5 h T4 + CPU |
| Effect on the 0.65 gate | **none**: the gate is a dataset property and stays 0.8345 FAIL | the only route that can move the gate (indicative, pilot-sized) |
| Expected benefit | lower worst-condition FPR at controlled TPR; quantifies how much robustness training buys | direct evidence on mechanism M1; informs whether Tier B should be smoothness-matched |
| Main risks | robustness may come from learning "degradation invariance" while still relying on smoothness; possible clean-AUC cost; small n | low match rates (especially SDXL); selection on observables only; circularity of the gate; content shift through selection |
| Claim it can support | "improved robustness to the tested degradations" (never "shortcut eliminated") | "smoothness-matched separation of X" or "separation mostly smoothness" (indicative) |

**Recommended order:**
1. **S0** (minutes, existing stored data) and **F3** (CPU) can proceed independently, once each is approved.
2. **S1** should wait for S0. S0 tells us whether the matched overlap exists and how large S1 must be.
3. **None of this approves Tier B or CP2.**

## 6. Decisions needed from you

1. Approve, modify or reject **S0** (analysis of stored data only).
2. Approve, modify or reject **S1** in principle. Generation would still need a separate go-ahead after S0.
3. Should the optional secondary generator-configuration arm be included in S1?
4. Gate role: confirm that the gate stays **0.65** and that pilot results are reported as indicative only. My recommendation: yes.
