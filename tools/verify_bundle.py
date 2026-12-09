"""Verify a trained model bundle after transfer from Colab (no retraining).

    .venv\\Scripts\\python.exe tools\\verify_bundle.py --bundle models\\cifake_v1\\models\\cifake_v1_deep
        [--expect-threshold 0.3084] [--cifake-root <dir>] [--n 1000]

A. Consistency: model card <-> weights <-> config <-> stored metrics.
B. Leakage re-check from split_manifest.csv against the local CIFAKE copy
   (pixel hashes of the exact train/val/test files used on Colab).
C. Reproduction: re-score a stratified sample of the official test split on this
   laptop (CPU) and compare with the Colab test metrics in the model card.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_detection_module import metrics                        # noqa: E402
from ai_detection_module.model_io import load_bundle, CLF_JSON, CLF_JOBLIB, CARD  # noqa: E402
from ai_detection_module.featurize import forensic_dim, global_features_batch      # noqa: E402

DEFAULT_ROOT = os.path.expanduser(
    r"~\.cache\kagglehub\datasets\birdy654\cifake-real-and-ai-generated-synthetic-images\versions\3")
RESULTS = []


def check(name, ok, detail=""):
    tag = "WARN" if ok is None else ("PASS" if bool(ok) else "FAIL")
    RESULTS.append((tag, name, detail))
    print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""))


def local_path(cid, root):
    m = re.search(r"(train|test)[\\/](REAL|FAKE)[\\/]([^\\/]+)$", cid)
    return os.path.join(root, m.group(1), m.group(2), m.group(3)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--expect-threshold", type=float, default=None)
    ap.add_argument("--cifake-root", default=DEFAULT_ROOT)
    ap.add_argument("--n", type=int, default=1000, help="test images to re-score (0 = skip, -1 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    card = json.load(open(os.path.join(a.bundle, CARD), encoding="utf-8"))
    clf, cfg, _ = load_bundle(a.bundle, device="cpu")
    W = json.load(open(os.path.join(a.bundle, CLF_JSON), encoding="utf-8"))
    thr = card["decision_threshold"]
    M = card.get("metrics", {})

    print("=" * 72, f"\nA. Consistency: {card['name']}")
    fd = forensic_dim(cfg)
    check("feature_dim = forensic + deep",
          card["feature_dim"] == fd + card["deep_dim"], f"{card['feature_dim']} = {fd} + {card['deep_dim']}")
    check("weights length = feature_dim",
          len(W["coef"]) == len(W["scaler_mean"]) == len(W["scaler_scale"]) == card["feature_dim"],
          f"coef {len(W['coef'])}")
    check("training meta feature_dim = card", clf.meta.get("feature_dim") == card["feature_dim"])
    check("uses_deep <-> deep_dim <-> config.use_deep",
          card["uses_deep_features"] == (card["deep_dim"] > 0) == bool(card["config"]["use_deep"]))
    check("input size recorded (config = data)",
          cfg.global_input_size == card.get("data", {}).get("input_size"),
          f"{cfg.global_input_size}")
    if card["uses_deep_features"]:
        check("CLIP / DINOv2 ids recorded", bool(cfg.clip_model and cfg.dino_model),
              f"{cfg.clip_model} + {cfg.dino_model}")
    check("threshold in (0,1)", 0 < thr < 1, f"{thr:.6f}")
    for k in ("test_at_threshold", "val_at_threshold"):
        if k in M:
            check(f"threshold == metrics.{k}.threshold", abs(M[k]["threshold"] - thr) < 1e-12)
    if a.expect_threshold is not None:
        check("threshold matches the value reported from Colab",
              abs(thr - a.expect_threshold) < 5e-5, f"card {thr:.6f} vs expected {a.expect_threshold}")
    for k, r in M.items():
        if not isinstance(r, dict) or "confusion_matrix" not in r:
            continue
        cm = r["confusion_matrix"]; tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
        n = tn + fp + fn + tp
        rec = {"accuracy": (tn + tp) / n, "precision": tp / (tp + fp) if tp + fp else 0,
               "recall": tp / (tp + fn) if tp + fn else 0, "false_positive_rate": fp / (fp + tn) if fp + tn else 0}
        bad = {m: (r[m], v) for m, v in rec.items() if abs(r[m] - v) > 1e-9}
        check(f"metrics.{k} consistent with its confusion matrix (n={n})", not bad and r["n"] == n,
              str(bad) if bad else "")
    try:
        import joblib, sklearn
        d = joblib.load(os.path.join(a.bundle, CLF_JOBLIB))
        rng = np.random.default_rng(0)
        X = np.asarray(W["scaler_mean"]) + np.asarray(W["scaler_scale"]) * rng.normal(size=(256, len(W["coef"])))
        diff = float(np.abs(d["model"].predict_proba(X.astype(np.float32))[:, 1] - clf.predict_batch(X)).max())
        check("portable JSON == sklearn joblib", diff < 1e-5, f"max |diff| {diff:.2e} (local sklearn {sklearn.__version__})")
    except Exception as e:
        check("joblib loads with local sklearn", None, f"{type(e).__name__}: {e} -- JSON weights are used instead")
    v = card.get("versions", {})
    import transformers, torch  # noqa
    check("transformers major version Colab vs local", None if str(v.get("transformers", "?"))[:1] != transformers.__version__[:1] else True,
          f"colab {v.get('transformers')} / local {transformers.__version__}")
    print("  data:", json.dumps(card.get("data", {}).get("leakage_checks", {})),
          "| source:", card.get("data", {}).get("source"))

    # ---------------------------------------------------------------- B. leakage
    man = os.path.join(a.bundle, "split_manifest.csv")
    if not (os.path.exists(man) and os.path.isdir(a.cifake_root)):
        print("\n(skip B/C: no split_manifest.csv or CIFAKE root)"); return finish(a)
    rows = list(csv.DictReader(open(man, encoding="utf-8")))
    print("=" * 72, f"\nB. Leakage re-check from split_manifest.csv ({len(rows)} rows)")
    paths = {r["id"]: local_path(r["id"], a.cifake_root) for r in rows}
    missing = [i for i, p in paths.items() if not p or not os.path.exists(p)]
    check("all manifest files found locally", not missing, f"{len(missing)} missing")
    ids = {s: {r["id"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    check("no file id shared between splits",
          not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]))
    lab_ok = all(("FAKE" in r["id"]) == (r["label"] == "1") for r in rows)
    check("labels match folder names (1 = FAKE)", lab_ok)
    print("  hashing pixels of all manifest images ...", flush=True)
    h = {i: hashlib.md5(np.asarray(Image.open(p).convert("RGB")).tobytes()).hexdigest()
         for i, p in paths.items() if p and os.path.exists(p)}
    pool = {h[i] for i in ids["train"] | ids["val"] if i in h}
    te_dup = sum(1 for i in ids["test"] if h.get(i) in pool)
    check("no test image pixel-identical to a train/val image", te_dup == 0, f"{te_dup} found")
    trv = [h[i] for i in ids["train"] if i in h]; vv = {h[i] for i in ids["val"] if i in h}
    check("no train image pixel-identical to a val image", not (set(trv) & vv))
    # informational: test FAKE twins in the FULL official train set (not sampled -> not leakage)
    full_train = set()
    for c in ("REAL", "FAKE"):
        d = os.path.join(a.cifake_root, "train", c)
        for f in os.listdir(d):
            full_train.add(hashlib.md5(np.asarray(Image.open(os.path.join(d, f)).convert("RGB")).tobytes()).hexdigest())
    tw = sum(1 for i in ids["test"] if h.get(i) in full_train)
    print(f"  info: {tw} kept test images have a pixel twin in the UNSAMPLED part of the official "
          f"train split (not seen in training -> not leakage for this model)")

    # ---------------------------------------------------------------- C. reproduce
    if a.n == 0:
        return finish(a)
    te_rows = [r for r in rows if r["split"] == "test"]
    rng = np.random.default_rng(a.seed)
    if a.n > 0 and a.n < len(te_rows):
        y_all = np.array([int(r["label"]) for r in te_rows])
        sel = np.concatenate([rng.choice(np.where(y_all == c)[0], a.n // 2, replace=False) for c in (0, 1)])
        te_rows = [te_rows[i] for i in sorted(sel)]
    print("=" * 72, f"\nC. Reproduce test metrics on this laptop (CPU, {len(te_rows)} official-test images)")
    deep = None
    if card["uses_deep_features"]:
        from ai_detection_module.features_deep import DeepFeatureExtractor
        deep = DeepFeatureExtractor(cfg)
        check("CLIP + DINOv2 load on CPU", deep.available, getattr(deep, "reason", ""))
    imgs = [np.asarray(Image.open(paths[r["id"]]).convert("RGB")) for r in te_rows]
    y = np.array([int(r["label"]) for r in te_rows])
    s = clf.predict_batch(global_features_batch(imgs, cfg, deep, batch_size=32))
    loc = metrics.binary_report(y, s, threshold=thr)
    ref = M.get("test_at_threshold", {})
    print(metrics.pretty(loc, f"Local re-score @ card threshold {thr:.4f}:"))
    n = len(y)
    for k in ("accuracy", "false_positive_rate", "recall"):
        if k in ref:
            p = ref[k]; nn = n / 2 if k in ("false_positive_rate", "recall") else n
            se = np.sqrt(max(p * (1 - p), 1e-6) / nn)
            check(f"{k}: local {loc[k]:.4f} vs Colab {p:.4f}", abs(loc[k] - p) <= 4 * se + 1e-9,
                  f"|diff| {abs(loc[k] - p):.4f}, 4*SE {4 * se:.4f}")
    if ref.get("roc_auc") is not None:
        check(f"roc_auc: local {loc['roc_auc']:.4f} vs Colab {ref['roc_auc']:.4f}",
              abs(loc["roc_auc"] - ref["roc_auc"]) < 0.01)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"verify_{card['name']}_scores.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "label", "p_ai"])
        for r, sc in zip(te_rows, s):
            w.writerow([r["id"], r["label"], f"{sc:.6f}"])
    return finish(a)


def finish(a):
    n_fail = sum(1 for t, *_ in RESULTS if t == "FAIL")
    n_warn = sum(1 for t, *_ in RESULTS if t == "WARN")
    print("=" * 72, f"\nSUMMARY: {len(RESULTS) - n_fail - n_warn} pass, {n_warn} warn, {n_fail} FAIL")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
