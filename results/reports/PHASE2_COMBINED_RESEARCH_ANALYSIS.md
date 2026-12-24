# Combined research analysis after AAWF-F2 and R3-D10-b v2 (2026-11-29)

This report covers six completed, independently validated experiments: R3-D8, R3-D9, AAWF-F1, R3-D10-a, AAWF-F2 and R3-D10-b v2.

* **All are exploratory.** Every result comes from the 119 development photos plus exploratory second looks: 28 validation photos, 55 FLUX images and TGIF.
* **Nothing has been approved:** CP2 and Phase 3 are not approved, the F2 dataset gate stays at **0.65**, no Tier B images have been generated, and no blockchain work has been done.
* **These are recommendations for your review.** Nothing below has been started.

Detailed reports:
* `reports/AAWF_F2_VALIDATION.md`;
* `reports/PHASE2_R3D10B_VALIDATION.md`;
* earlier reports: `reports/PHASE2_R3D8_VALIDATION.md`, `PHASE2_R3D9_VALIDATION.md`, `AAWF_F1_VALIDATION.md` (+ `AAWF_F1_ROOT_CAUSE_ANALYSIS.md`), `PHASE2_R3D10A_VALIDATION.md`.

---

## 1. All completed experiments side by side

| Experiment | Question | Frozen verdict | Strongest positive evidence | Decisive failure |
|---|---|---|---|---|
| **R3-D8** (CPU) | Can class-independent processing remove the F2 smoothness shortcut? | closed, negative | best treatment lowers the shortcut probe from 0.851 to 0.751 | gate 0.65 never reached; SDXL ≥ 0.88 under every treatment; noise treatments destroy forensic cues |
| **R3-D9** (CPU) | Does training on aligned real-vs-VAE pairs give a decoder trace that transfers? | NOT SUPPORTED (C2–C5) | transfers to F2 at AUC 0.82–0.90 with **0 FP in 84 validation decisions**; less blur-dependent than CLIP | frozen features barely see the trace (0.60–0.70); TPR 0.11–0.54; leave-one-decoder-out 0.58–0.67 |
| **AAWF-F1** (CPU) | Does adaptive multi-detector fusion beat the best single detector robustly? | NOT SUPPORTED | fusion AUC 0.950 vs 0.934 (best single) | gain < 0.02 on 2 of 3 seeds; blur FPR 20–34%; estimator leakage 0.832; adaptive gain not shown |
| **R3-D10-a** (CPU) | Is there a low-level decoder trace in residuals? | TRACE NOT SUPPORTED (degradation-sensitive, inconclusive control) | native trace AUC 0.85–0.87, decoder-general (L5) | 0.61–0.65 through our JPEG view; blur/down AUC 0.52–0.57 with FPR +25 points |
| **AAWF-F2** (CPU) | Do robustness-constrained thresholds or weights make fusion robust? | **NOT FEASIBLE** | worst-condition FPR 0.216 → **0.123** (RF) while AUC stays 0.945 | no arm meets P1 in all seeds; adaptive unsupported; estimator either leaks or is blind (accuracy 0.43) |
| **R3-D10-b v2** (T4) | Does a training-free reconstruction distance detect AI images robustly? | **NOT SUPPORTED** | B1 passes (AUC 0.812, FPR 5/73); FLUX AUC 0.875 | blur 0.8 / down 0.5 push authentic FPR to 0.45 / 0.41; no gain over CLIP + DINOv2 |

**Common pattern:** every detector family, however it works, loses authentic specificity under **blur σ 0.8 and down-scaling ×0.5**:

| Detector | Blur 0.8 / down 0.5 result |
|---|---|
| CLIP (F1, F2) | authentic FPR up to 0.16–0.22 |
| low-level residual trace (R3-D10-a) | AUC 0.52–0.57 |
| reconstruction distance (R3-D10-b) | authentic FPR 0.41–0.45 |
| **DINOv2 (exception)** | FPR flat at ≈ 0.08 in every condition, but weaker (AUC 0.88) |

---

## 2. What we have successfully achieved

1. **A verified, reproducible experimental pipeline.**
   * Six pre-registered, write-once-frozen experiments ran on Colab.
   * Each was imported read-only and reproduced independently, with exact or rounding-level agreement, including all bootstrap CIs. For F2: 75,346 values per seed with 0 mismatches.
   * No verdict was ever retuned.
   * All earlier evidence remains hash-identical.
2. **A strong clean-condition global detector** (exploratory): CLIP + DINOv2 fusion reaches AUC about 0.95 on development photos, 0.89 on validation and 0.90 on unseen FLUX.
3. **A characterised and partly mitigated false-positive problem.**
   * The failure mode is known exactly: blur 0.8 and down 0.5 shift CLIP's authentic scores; noise σ 4 hides AI images.
   * Robust condition-wise thresholds roughly halve the worst-condition FPR (0.22 → 0.12) at a modest TPR cost.
4. **A condition-stable anchor detector:** DINOv2-F2 has the flattest FPR across all 18 conditions in every experiment.
5. **Negative results that rule options out**, all within the tested configurations:
   * frozen-feature aligned-pair training (R3-D9);
   * class-independent shortcut mitigation (R3-D8);
   * adaptive, condition-estimated weighting (F1, F2);
   * low-level residual traces (R3-D10-a);
   * reconstruction distance (R3-D10-b) as robust detectors.
6. **Methodological safeguards that worked:**
   * source-grouped nested evaluation;
   * leakage gates (which caught the estimator problem);
   * write-once freezes before any validation data were touched;
   * a pre-execution erratum process (R3-D10-b) that fixed a statistical defect before results existed.

## 3. Which methods are scientifically supported?

**None meets its own pre-registered robustness criteria.**

Supported only as exploratory, descriptive findings on development data:

| Finding | Evidence | Strength |
|---|---|---|
| Fusion improves clean separation over the best single detector | F1 HF3 significant; F2 AUC 0.945–0.948 vs 0.934 / 0.879 | moderate (development data) |
| Robust thresholds lower the worst-condition FPR vs F1's operating point | F2 0.216 → 0.123; passes P4 in 2 of 3 seeds; H2 p 0.020 (Holm 0.080, **not significant**) | weak |
| DINOv2 is the most condition-stable single detector | max FPR increase 0.014 (F2); only detector passing the provisional DLR in F1 | moderate |
| AI images separate from authentic at above-chance AUC by reconstruction distance, under every tested degradation | R3-D10-b Q1–Q4 Holm p 0.002 | strong for "AUC > 0.5" only |
| A 16-channel VAE is a more general reconstruction reference than 4-channel VAEs | R3-D10-b decoder matrix (0.97–0.98 vs 0.79) | descriptive |

## 4. Which methods failed and why

| Method | Why it failed (root cause) |
|---|---|
| Adaptive / condition-estimated weighting (F1, F2) | **Leak-accuracy conflict.** The measurements that identify a degradation also separate AI from authentic, because F2 images are smoother. Leak-free estimators are blind (accuracy 0.43). Even the oracle adds ≤ 0.012 TPR. |
| Robust fusion to the P1 standard (F2) | **Two-sided trade-off:** blur raises false positives, noise σ 4 lowers TPR. **Seed instability** of the robust threshold (wFPR 0.08–0.15). And a **criterion with low power:** an ideal detector meets the worst-of-10 FPR ≤ 0.10 rule at α 0.10 in only 26–41% of seeds. |
| Reconstruction distance (R3-D10-b) | It measures how much **fine detail** an image has: degraded authentic photos become "easy to reconstruct". It is also decoder-asymmetric (4-ch VAEs miss SD3.5 images). |
| Low-level residual trace (R3-D10-a) | The trace lives in high-frequency, textured regions and is removed by JPEG re-encoding, blur and down-scaling. |
| Aligned-pair training on frozen features (R3-D9) | The VAE trace is mostly invisible to frozen semantic embeddings; it transfers with high specificity but low recall. |
| Shortcut mitigation (R3-D8) | The smoothness difference is in the generated data itself. Class-independent processing that reduces it destroys information first. |

**One underlying cause links most of these: smoothness entanglement.**
* The generated F2 images are systematically smoother than their authentic photos. The F2 dataset gate is at 0.8345 against 0.65, driven by hf_ratio and sharpness.
* Detectors trained or calibrated on these data partly learn "less fine detail = AI".
* Blur and down-scaling then make authentic photos look like AI images.
* So it is still unresolved how much of the clean-condition separation is generator evidence and how much is this cue.

## 5. Which detection signals should be retained

| Signal | Retain? | Role |
|---|---|---|
| **DINOv2-F2** | **yes** | condition-stable anchor; FPR control |
| **CLIP-F2** | yes, with care | strongest clean separator (0.93–0.98), but the main source of smoothing false positives; use only inside fusion with robust thresholds |
| **Robust (per-condition maximum) thresholds**, e.g. RF | yes | operating-point method; needs a finite-sample margin (α ≈ 0.05-type) and a power check |
| Per-cell thresholds | yes (diagnostic) | recover TPR in hard conditions (lowest-condition TPR 0.54 → 0.66) without lowering wFPR |
| SD3.5-VAE reconstruction distance (R3-D10-b) | exploratory diagnostic only | clean-image, generator-general reference; **not** for AAWF integration (no complementarity, not robust) |
| R3-D10-a low-level trace | diagnostic only | native, unprocessed images only |
| Adaptive condition-estimated weighting | **no** | no supported gain, leakage risk |
| Aligned CLIP (R3-D9) as a standalone detector | no | low recall (TPR 0.17 in F2) |

## 6. Is the global AI detection framework ready for independent evaluation?

**No, not for a confirmatory evaluation.**
* **No robustness criterion met.** No method met its pre-registered robustness criteria, even on development data.
* **Thresholds transfer poorly.** Operating points fitted on the 119 photos give higher FPR on new photos: F2 validation wFPR 0.26 and FLUX 0.18; R3-D10-b validation clean FPR 3/18 and FLUX 10/55.
* **The gate still fails.** The F2 dataset gate fails (0.8345 > 0.65), so any evaluation on these generated data inherits the smoothness confound.
* **No fresh data.** Tier B generation is not approved, and the 28 frozen test candidates have **one** pre-registered use. Spending it now would only confirm known failures. I recommend keeping them untouched.

**What could be evaluated later:** a narrower, honestly scoped claim such as "clean-condition fusion AUC ≥ 0.90 on unseen photos, with the FPR reported per condition". That needs a frozen final method and your approval.

## 7. What remains unresolved

1. **Smoothness entanglement.** Do the detectors still work on AI images whose high-frequency statistics match authentic photos? This is the central open question; it ties to the gate-role decision, which is still pending.
2. **Threshold transfer.** False-positive control fitted on development photos overshoots on new photos.
3. **The heavy-noise TPR collapse** (σ 4) for CLIP-containing detectors.
4. **Local or partial AI edits.** TGIF spliced edits are at chance for every global method. The R3-D10-b TGIF local-map stage was **not implemented** (my omission), so reconstruction-based local maps are untested.
5. **Seed instability** of robust thresholds, and the small sample (119 / 28 / 55 photos).
6. **No pre-freeze power check on F2's criteria.** Seen in hindsight, P1's α 0.10 worst-of-10 rule has low power. Future criteria should be checked by simulation before freezing, as the R3-D10-b erratum did.

## 8. Recommended next step (for your review; nothing started)

**Recommendation 1: close and consolidate (no compute).**
* Accept F2 (NOT FEASIBLE) and R3-D10-b v2 (NOT SUPPORTED) as frozen negative results.
* Consolidate the six experiments into a thesis/supervisor chapter: "robust global AI-image detection on frozen foundation features". The supervisor summary is ready: `reports/SUPERVISOR_PROGRESS_SUMMARY_2026-11-29.md`.

**Recommendation 2: one CPU design proposal (design only, for approval) — AAWF-F3, degradation-augmented level-0 training.**
* **What is untested.** In F1/F2 the CLIP and DINOv2 heads were trained on **clean images only**; degradations entered only at the fusion or threshold level. Training the heads on degraded copies of **both** classes has not been tried.
  * The degraded copies would be the K_train conditions already stored as features, so no new images are needed.
  * This is the standard augmentation remedy (e.g. Wang et al., CVPR 2020).
* **Proposed design elements:**
  * DINOv2-anchored;
  * evaluated on K_unk, validation and FLUX;
  * criteria power-checked by simulation **before** freezing;
  * the margin of the R3-D10-b α 0.05 operating point;
  * a decision rule written in advance for what would count as "worth Tier B".
* **Risks:**
  * the smoothness cue may survive augmentation;
  * clean AUC may drop.
* **Scope:** CPU only, about 1–3 h on Colab, no generation.

**Decisions only you can make, which these results inform:**
* **(a) Role of the F2 dataset gate.** Smoothness-matched generation vs accepting the gate failure with explicit disclosure.
* **(b) Whether Tier B generation should be proposed for CP2 at all** before a method meets its robustness criteria. My view: not yet.

**Not recommended now:**
* trainable CNN/ViT fine-tuning (GPU, larger scope, same data confound);
* further adaptive-weighting variants;
* integrating R3-D10-b into AAWF;
* spending the 28 test candidates;
* blockchain work.
