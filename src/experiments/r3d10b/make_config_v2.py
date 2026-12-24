"""R3-D10-b pre-execution erratum E1 (approved by the user 2026-11-27): derive the revised configuration v2 from the frozen v1 configuration.
    .venv\\Scripts\\python.exe experiments\\r3d10b\\make_config_v2.py
* verifies the frozen v1 config (cbdceb60...) and keeps a byte copy as resources/config_v1_frozen.json (provenance; never used for thresholds);
* writes resources/config.json = v2 (only `version`, `threshold` and the new `erratum` block differ; criteria, data, AEs, scores,
  statistics and verdict rules are carried over unchanged and checked to be identical).
Idempotent: refuses if an existing v2 differs from what this script produces.
"""
import hashlib, json, pathlib, shutil

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "aawf_r3d10b" / "resources"
V1_SHA = "cbdceb600f57aaadda091093de19a8e9cdde74f48e842a9386b2bf2fb7e9ae90"
ARCHIVE_V1 = HERE / "archive_v1" / "aawf_r3d10b" / "resources" / "config.json"      # byte-identical extract from package 93853f5c
text_sha = lambda p: hashlib.sha256(open(p, encoding="utf-8").read().encode()).hexdigest()   # same rule as core.config_sha256

assert text_sha(ARCHIVE_V1) == V1_SHA, "archived v1 config is not the frozen cbdceb60 config"
v1_copy = RES / "config_v1_frozen.json"
if not v1_copy.exists():
    shutil.copy2(ARCHIVE_V1, v1_copy)
assert text_sha(v1_copy) == V1_SHA
v1 = json.loads(open(v1_copy, encoding="utf-8").read())

v2 = json.loads(json.dumps(v1))
v2["version"] = "r3d10b_v2_erratum1"
v2["threshold"] = {
    "primary": "alpha = 0.05 (erratum E1). Operating point fitted on TRAINING (S) clean A1 authentic scores only.",
    "secondary_diagnostic": "alpha = 0.10 (the original v1 operating point), same rule, reported for every threshold metric as a diagnostic comparison; never used by any criterion or verdict",
    "rule": "finite-sample upper-quantile rule: sort the n finite training authentic scores in descending order s_(1) >= ... >= s_(n); k = floor(alpha * n); "
            "tau = nextafter(s_(k+1), +inf); an image is flagged AI iff its score >= tau. At most k training authentic images are flagged "
            "(training FPR <= k/n <= alpha); scores tied with s_(k+1) are never flagged, so ties can only lower the training FPR. "
            "k = 0 gives tau just above the maximum (no training authentic image flagged). Non-finite scores are excluded before sorting; "
            "an empty training set is refused (error), never a default threshold.",
    "S": "grouped 5-fold cross-fit on S (folds = rank of sha256('r3d10b|tau|'+group) mod 5): each held-out fold is scored with tau fitted on the other four folds",
    "C_X": "C (validation second look) and X (FLUX) are scored with tau fitted on ALL S clean A1 authentic scores of the same score type (s_cross / s_deploy / individual AE), "
           "computed and stored in S_results.json before the write-once freeze; C and X scores are never used to fit any threshold. "
           "The FLUX-AE diagnostic has no training scores, so it reports AUC only (no threshold metrics).",
    "fpr_increase": "FPR(authentic under the condition) - FPR(clean authentic), both at the same (primary) tau",
    "reporting": "every threshold metric reports exact FP / TN / TP / FN counts, FPR and TPR with Wilson 95% intervals, the alpha and the tau rule used",
}
v2["erratum"] = {
    "id": "R3-D10b-E1",
    "approved_by_user": "2026-11-27, option (b): pre-execution erratum",
    "supersedes_config_sha256": V1_SHA,
    "changes": [
        "primary training-threshold FPR target alpha 0.10 -> 0.05",
        "the original alpha 0.10 operating point is retained as a secondary diagnostic comparison",
        "finite-sample quantile and tie handling specified explicitly (rule unchanged); empty training set refused",
        "all thresholds fitted on training data only: C and X use thresholds fixed from S before the freeze (v1 code cross-fitted them within C / X)",
        "exact FP counts and Wilson 95% intervals reported for every threshold metric",
    ],
    "unchanged": "B1 evaluation FPR limit 0.10; every AUC, CI-lower, TPR, FPR-increase, B4, B5 criterion; Holm Q1-Q4; verdict rules; data; decoder banks; scores; statistics",
    "justification": "With the rule tau = nextafter(s_(k+1)), k = floor(alpha n), the probability that a new exchangeable authentic score is flagged is "
                     "(k+1)/(n+1) (conformal rank argument, continuous scores), e.g. 10/96 = 0.104 for alpha 0.10 and n = 95 training-fold photos, i.e. "
                     "slightly ABOVE the B1 evaluation limit of 0.10. With about 73 evaluated photos the observed held-out FPR then exceeds 0.10 in "
                     "roughly half of all runs even for a perfectly separating detector (laptop planted-data check: AUC 1.0 failed the FPR clause in 3 of 6 seeds), "
                     "so the B1 FPR clause measured sampling noise rather than the detector. Fitting the operating point at alpha 0.05 "
                     "(expected held-out FPR about (floor(0.05 n)+1)/(n+1) = 5/96 = 0.052) leaves a margin below the unchanged 0.10 limit. Null-detector check (continuous authentic scores, 119 photos, 73 evaluated, the actual cross-fit folds, 4,000 simulations): P(observed FPR > 0.10) = 0.53 at alpha 0.10 vs 0.002 at alpha 0.05 (binomial approximation 0.50 vs 0.036).",
    "caveats": [
        "the more conservative threshold may reduce recall (TPR at tau); the B1 TPR >= 0.40 requirement is unchanged",
        "alpha 0.05 does NOT guarantee an evaluation FPR <= 0.10: the observed FPR is a binomial count on about 73 photos and can still exceed the limit",
        "a perfect AUC does not guarantee threshold-level performance: TPR and FPR at tau depend on the threshold estimate and the sample",
    ],
    "pre_execution_statement": "Made before any real R3-D10-b result existed: no real-VAE or real-LPIPS score, no Colab run and no R3-D10-b store "
                               "(phase2_store/r3d10b_aeroblade*) exist; laptop runs used SIMULATED stand-in decoders on 30 training photos and pseudo-validation only, "
                               "and never accessed validation, FLUX or TGIF scores for this experiment.",
}
for k in v1:
    if k not in ("version", "threshold"):
        assert v2[k] == v1[k], f"{k} must be unchanged"
assert v2["criteria"]["B1"]["max_fpr"] == 0.10

txt = json.dumps(v2, indent=1, sort_keys=True)
p = RES / "config.json"
cur = open(p, encoding="utf-8").read() if p.exists() else None
if cur is not None and hashlib.sha256(cur.encode()).hexdigest() not in (V1_SHA, hashlib.sha256(txt.encode()).hexdigest()):
    raise SystemExit("resources/config.json is neither v1 nor this v2: refusing to overwrite")
p.write_bytes(txt.encode("utf-8"))
print("v1 (frozen, preserved):", V1_SHA)
print("v2 (erratum E1)       :", hashlib.sha256(txt.encode()).hexdigest())
