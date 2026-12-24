# R3-D10-b pre-execution erratum E1: primary training operating point α = 0.05

| | |
|---|---|
| Erratum ID | **R3-D10b-E1** |
| Approved | 2026-11-27 by the user (option (b) of the delivery report) |
| Applies to | R3-D10-b AEROBLADE-style reconstruction distance (supporting, exploratory) |
| Original frozen config (preserved) | `cbdceb600f57aaadda091093de19a8e9cdde74f48e842a9386b2bf2fb7e9ae90` (`r3d10b_v1`) |
| Revised config | **`8e0b448a2068b778015926e507133171451c67dd283424d0628541b7f033c272`** (`r3d10b_v2_erratum1`) |
| Original package (preserved) | `experiments/r3d10b/dist/aawf_r3d10b_package.zip`, sha256 `93853f5c3fb2b52cebd58058cf680d084c5f35cbaa51e3f0fe97e119dea46142` |
| Revised package | `experiments/r3d10b/dist/v2/aawf_r3d10b_v2_package.zip` (sha256 in `dist/v2/aawf_r3d10b_v2_package.zip.sha256` and in the delivery report) |
| Design | `docs/PHASE2_R3D10B_AEROBLADE_DESIGN.md` §10 is **unchanged**. This erratum amends only §10.2 (thresholds) as listed below. |

## 1. Pre-execution statement

This amendment was made **before any real R3-D10-b result existed**:
- No real-VAE or real-LPIPS reconstruction distance has ever been computed.
- No Colab run of R3-D10-b has taken place.
- No `phase2_store/r3d10b_aeroblade*` folder or import exists in `data/incoming` or `data/colab_runs`.

The only R3-D10-b executions were the laptop tests and dry runs:
- They used **simulated stand-in decoders, which are not VAEs**.
- They ran on 30 training photos, with "validation" made of other training photos.
- They never touched the validation, FLUX or TGIF data of this experiment.

The motivating evidence is purely methodological: a planted-data unit test plus the analytic and simulated calculation in §3.

## 2. What changes and what does not

**Changes** (only the `version` and `threshold` fields of the config, plus a new `erratum` block):

1. **Primary operating point.** The training-threshold FPR target becomes **α = 0.05** (v1: 0.10). It is used for every criterion that involves a threshold: B1 TPR/FPR, and the B2/B3 FPR increase.
2. **Secondary diagnostic.** The original α = 0.10 operating point is computed with the same rule and reported next to every threshold metric, labelled `alpha10_DIAGNOSTIC`. **It is never used by a criterion or verdict.**
3. **Finite-sample rule and ties made explicit.** The rule itself is unchanged from v1; see §4. An empty training set is now refused instead of producing a default threshold.
4. **All thresholds fitted on training data only.**
   - S is scored with grouped 5-fold cross-fitting within S, as in v1.
   - **C and X are scored with thresholds fitted on all S clean authentic scores.** These are stored in `S_results.json["thresholds_for_C_X"]` before the write-once freeze, so they are covered by its hash.
   - The v1 code cross-fitted C and X thresholds on C's and X's own authentic photos; that is now removed.
   - The FLUX-AE diagnostic has no training scores, so it reports AUC only.
5. **Reporting.** Every threshold metric reports exact FP / TN / TP / FN counts, FPR and TPR with Wilson 95% intervals, and the α used. The v1 code already reported the counts and intervals; the α label is new.

**Unchanged (verified field by field against v1 in the test suite):**
- **the B1 evaluation FPR limit of 0.10**;
- all AUC, CI-lower and TPR (≥ 0.40) requirements;
- the B2/B3 FPR-increase limits (≤ 0.10);
- B4 and B5;
- Holm Q1–Q4;
- verdict rules, data, decoder banks, score definitions, bootstrap and statistics.

There are no new images, no change to the F2 gate (0.65), and no integration into AAWF.

## 3. Scientific justification

Consider the v1 rule, τ = nextafter(s₍ₖ₊₁₎), k = ⌊αn⌋, with each image flagged iff s ≥ τ:
- The rule flags at most k of the n training authentic scores, so the training FPR is ≤ α.
- For a new authentic score that is exchangeable with the training scores (continuous scores), the probability of being flagged is **(k+1)/(n+1)**. This follows from the rank argument used in conformal prediction.
- With n ≈ 95 training-fold photos and α = 0.10, that probability is 10/96 = **0.104**, slightly *above* the B1 evaluation limit of 0.10.

The B1 FPR is observed on about 73 primary photos (PixArt + SD3.5). The observed held-out FPR therefore exceeds 0.10 in roughly half of all runs, **whatever the detector's quality**:

| Check | α = 0.10 (v1) | α = 0.05 (E1) |
|---|---|---|
| Flag probability (k+1)/(n+1), n = 95 | 10/96 = 0.104 | 5/96 = 0.052 |
| P(observed FPR > 0.10), binomial on 73 photos | 0.50 | 0.036 |
| P(observed FPR > 0.10), simulation: real cross-fit folds, 119 photos, 73 evaluated, 4,000 runs | 0.53 | 0.002 |
| Planted data, perfectly separated (AUC 1.0), 6 seeds: B1 FPR clause failed | 3 of 6 | 0 of 6 (FPR 0.025–0.063) |

Under v1, the B1 FPR clause would largely measure threshold sampling noise rather than the detector. At α = 0.05 the expected held-out FPR (about 0.052) leaves a margin below the unchanged 0.10 limit. The limit still binds a detector whose authentic scores are not exchangeable between folds, for example under a shift between generators.

## 4. Threshold specification (config v2 `threshold`)

* **Rule** (`core.tau_rule`). Applied to the training (S) clean A1 authentic scores of the same score type: s_cross, s_deploy or an individual AE.
  1. Drop non-finite scores.
  2. Sort descending: s₍₁₎ ≥ … ≥ s₍ₙ₎.
  3. Set k = ⌊α·n⌋ and **τ = nextafter(s₍ₖ₊₁₎, +∞)**.
  4. Flag an image as AI iff s ≥ τ.
* **Properties of the rule:**
  - At most k training authentic images are flagged, so the training FPR is ≤ k/n ≤ α.
  - **Scores tied with s₍ₖ₊₁₎ are never flagged**, so ties can only lower the training FPR.
  - k = 0 (n < 20 at α = 0.05) gives τ just above the maximum, so no training authentic image is flagged.
  - An empty training set raises an error.
* **S:** grouped 5-fold cross-fit. Folds are the rank of sha256('r3d10b|tau|'+group) mod 5, unchanged. Each held-out fold is scored with τ from the other four folds.
* **C and X:** a single τ per score type from all S scores, fixed before the freeze. C and X scores never fit any threshold.
* **FPR increase (B2, B3):** FPR(authentic under the condition) − FPR(clean authentic), both at the same primary τ.

## 5. Caveats (also printed in every verdict)

* The more conservative threshold **may reduce recall**: TPR at τ can fall. The B1 TPR ≥ 0.40 requirement is unchanged and may now fail where it would have passed at α = 0.10. The α = 0.10 diagnostic makes this visible.
* α = 0.05 **does not guarantee** an evaluation FPR ≤ 0.10. The observed FPR is a binomial count on about 73 photos and can still exceed the limit, by chance or because of a real shift.
* **A perfect AUC does not guarantee threshold-level performance.** TPR and FPR at τ depend on the estimated threshold and the sample.

## 6. Implementation and verification

- **Code** (v2 sources in `experiments/r3d10b/`; v1 sources in `experiments/r3d10b/archive_v1/`, extracted byte-identically from package `93853f5c`):
  - `core.py`: config v2 and preserved-v1 hash checks, `ALPHA = 0.05`, `ALPHA_DIAG = 0.10`, explicit `tau_rule`.
  - `runner.py`: α-aware cross-fit, S-fixed thresholds for C/X, the α = 0.10 diagnostic block, α labels.
  - `recon.py`: `ae_selfcheck` for the mandatory real-decoder check on Colab.
  - Notebook: the new **V** cell (real decoder + LPIPS checks must pass before any scoring) and the separate output folder `r3d10b_aeroblade_v2`.
- **Config generator:** `experiments/r3d10b/make_config_v2.py`. It is idempotent, verifies v1 first, and checks that all non-threshold fields are identical.
- **Tests:** `aawf_r3d10b.tests_r3d10b` passes **11/11**. The new or changed tests cover:
  - config v2 plus the preserved v1;
  - finite-sample k, ties, non-finite and empty input;
  - α = 0.05 vs 0.10 on continuous scores;
  - training-only C thresholds;
  - real-VAE self-check logic.
- **Results:** test output and dry runs are in `reports/R3D10B_E1_DELIVERY.md`.
- **Mandatory on Colab before any scoring:** the real LPIPS layer-2 self-check (cell G) and the real-decoder checks (cell V). If either fails, the notebook stops.
