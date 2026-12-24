# Operating-point targets: decisions for the research team (D7)

**Status:** decision document. **No numerical target is set here.** Every value is left for the research team. The examples in §3 are arithmetic illustrations, not recommendations.

## 1. What has to be decided, and why it is a team decision

| # | Target | What it controls | Why it is a value judgement |
|---|---|---|---|
| T1 | **False-positive limit L_full** | share of images *without* AI involvement wrongly reported as "fully AI-generated" | the cost of falsely accusing a genuine image |
| T2 | **False-positive limit L_partial** | share of images without AI involvement wrongly reported as "partially AI-modified" | as T1. It may differ, because a partial claim is localised and reviewable |
| T3 | **Limit L_nonAI→AI** | share of **non-AI-manipulated** images reported as AI-involved (ADR-2) | keeps "edited" and "AI" separate in practice |
| T4 | **Limit L_manip** | share of unmanipulated images flagged as "non-AI manipulation indicated" | the cost of falsely flagging manipulation |
| T5 | **Minimum coverage c_min** | share of images that receive a decision (not "uncertain"), per class | usefulness vs caution. Set it separately for images without AI and for AI images if needed |
| T6 | **Maximum error among decided images r_max** | error rate among non-abstained outputs, overall and per class | the reliability promised when the system does answer |
| T7 | **Confidence level 1 − δ** | how certain the bounds in T1–T6 must be (for example, one-sided 95%) | the strength of the statistical guarantee |
| T8 | **Pooled or per-condition** | whether T1–T6 must hold pooled over conditions or in the worst registered condition | robustness promise vs data cost (§3) |
| T9 | **Which conditions count** | the registered degradations for the global branch (F2/F3 K_train, K_unk). For the local branch, the conditions are **not yet defined** and need a decision | defines the scope of a robustness claim |
| T10 | **Priority when targets conflict** | for example, keep the FPR limit and accept lower coverage, or the reverse | trade-off policy |

## 2. What can be assessed from data (no team decision needed)

| Assessment | How | Status |
|---|---|---|
| Whether a target is **certifiable** with the available photos | sample-size arithmetic (§3) | possible now (arithmetic only) |
| The finite-sample behaviour of the selection rule | simulation with synthetic exchangeable scores (as done for F3) | needs approval; no fitting on real data |
| The achievable TPR and coverage at a candidate L | out-of-fold scores on development data | needs approval (analysis of stored predictions or new fits) |
| Threshold values | the frozen, pre-registered selection rule on validation data | only after targets and rules are frozen |

## 3. Sample sizes needed to support a target (mathematics)

**Zero-or-few-error certification** (one-sided Clopper–Pearson). The count is **photos** (independent sources), not images, crops or conditions.

| Rate to certify (illustration) | 95%, 0 errors | 95%, 1 error | 99%, 0 errors |
|---|---|---|---|
| 0.10 | 29 | 46 | 44 |
| 0.05 | 59 | 93 | 90 |
| 0.02 | 149 | 236 | 228 |
| 0.01 | 299 | 473 | 459 |

**What current sets can certify at best** (95%, 0 errors):

| Set | Photos | Best certifiable rate |
|---|---|---|
| Tier A (28, single use) | 28 | ≈ 0.10 |
| TGIF testing (restricted) | ≈ 83 | ≈ 0.036 |
| F2 development S (validation-type only, worn) | 119 | ≈ 0.025 |

**Other constraints:**
* **Per-condition (worst-case) targets** need the bound to hold in every registered condition at once, on the same photos. That requires simultaneous control: a stricter per-condition confidence (for example δ divided by the number of conditions) or a correspondingly conservative quantile, so more photos. F2's simulation: with 119 photos, even an ideal detector met a held-out worst-of-10 FPR ≤ 0.10 in only 26–41% of seeds at α 0.10.
* **Coverage precision.** A ±0.05 CI half-width at coverage near 0.5 needs about 385 images per group reported.
* **Error among decided images.** The certification count applies to the number of **decided** images: certifying r_max with zero errors needs about 3/r_max decided images.
* **Multiple targets.** Each target T1–T6, per class and per condition, needs its own adequate n. Shared photos can serve several targets, but a confirmatory claim of k targets should control the family-wise error (for example with Holm), which raises n.

## 4. Decisions requiring research-team approval

1. Values of **L_full, L_partial, L_nonAI→AI, L_manip** (T1–T4).
2. **c_min** per class (T5) and **r_max** (T6).
3. **Confidence level** (T7) and the family-wise error policy across targets.
4. **Pooled or per-condition** for each target (T8), and the **condition list**, especially for the local branch (T9).
5. **Conflict priority** (T10).
6. **What happens when a target is infeasible** with the available data: revise the target, or acquire data (Tier B / bridging data). This must be decided **before** any held-out result is seen.

**After approval:** feasibility check (§3) → pre-registration of targets and selection rules → selection on validation data → freeze → single-use confirmation.
