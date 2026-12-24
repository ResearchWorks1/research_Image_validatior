"""AAWF-F3 technical gates T3 / T4 (design v5 §6.1) and the write-once freeze. P1, 2026-11-30. No model fitting.

T3  completeness and isolation: every (photo, condition, class) scored exactly once per unit and seed, in the expected fold; level-1
    rows only from that fold's outer-training photos and exactly the expected threshold conditions (LOFO: none of family h; LOGO: no
    photo of the held-out generator); every recorded threshold equals the frozen rule recomputed from the recorded level-1 OOF
    scores; every stored decision equals score >= threshold; scores finite; recipes recorded.
T4  freeze.json written once (identical rewrite = no-op, different content refused) with freeze.sha256; require_freeze re-hashes
    every frozen file. C/X access is refused unless require_freeze passes (the C/X stage itself is not part of P1).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from aawf_f3 import core as K, evaluate as EV

N_CONDS = len(K.K_TRAIN) + len(K.K_UNK)


def expected_folds(variant, photos, M):
    """-> list of (train_set, test_set) for a unit variant."""
    groups = [p["group"] for p in photos]
    if "-LOGO-" in variant:
        g = variant.split("-LOGO-")[1]
        te = {i for i, p in enumerate(photos) if p["gen"] == g}
        return [(set(range(len(photos))) - te, te)]
    return [(set(map(int, tr)), set(map(int, te))) for tr, te in M["F1"].folds(groups, 5, "outer")]


def _thr_pairs(r, method):
    if method in ("RF@0.05", "RF"):
        return r["thr"][method]["ROB05"], r["thr"][method]["ROB10"]
    if method in ("R1", "R2"):
        return r["thr_single"][method]["ROB05"], r["thr_single"][method]["ROB10"]
    return r["davg"]["tau05"], r["davg"]["tau10"]


def completeness(units, photos, M, seeds=None):
    """T3 over all units. Returns {"pass": bool, "failures": [...], "n_checks": int}."""
    seeds = seeds or K.SEEDS
    C = M["C"]
    fails, n = [], 0

    def chk(ok, msg):
        nonlocal n
        n += 1
        if not ok:
            fails.append(msg)

    for variant, by_seed in units.items():
        tau_conds, eval_conds, _ = EV.scope_of(variant)
        ef = expected_folds(variant, photos, M)
        for s in seeds:
            tag = f"{variant}|s{s}"
            if s not in by_seed:
                chk(False, f"{tag}: unit missing"); continue
            u = by_seed[s]; f = u["flat"]; recs = u["recs"]
            chk(len(recs) == len(ef), f"{tag}: {len(recs)} fold records, expected {len(ef)}")
            pos, cond, y, fold = (np.asarray(f[k]) for k in ("pos", "cond", "y", "fold"))
            row_keys = ["pos", "cond", "y", "fold"] + [k for k in f if k.startswith(("scores|", "dec|"))]
            chk(len({len(np.asarray(f[k])) for k in row_keys}) == 1, f"{tag}: per-row arrays have different lengths")
            keys = list(zip(pos.astype(int).tolist(), cond.tolist(), y.astype(int).tolist()))
            chk(len(keys) == len(set(keys)), f"{tag}: duplicate (photo, condition, class) rows")
            want = {(p, c, lab) for _, te in ef for p in te for c in K.K_TRAIN + K.K_UNK for lab in (0, 1)}   # all 18 conditions scored
            chk(set(keys) == want, f"{tag}: scored rows differ from the expected set ({len(set(keys))} vs {len(want)})")
            fold_of = {p: o for o, (_, te) in enumerate(ef) for p in te}
            chk(all(fold_of.get(int(p)) == int(o) for p, o in zip(pos, fold)), f"{tag}: fold column differs from the expected folds")
            for m in EV.methods_of(variant):
                if f"scores|{m}" in f:
                    chk(bool(np.all(np.isfinite(np.asarray(f[f"scores|{m}"], float)))), f"{tag}: non-finite scores {m}")
            for r in recs:
                o = int(r["fold"]); tr, te = ef[o]
                lr = r["level1_rows"]; lp = np.asarray(lr["pos"], int); lc = np.asarray(lr["cond"]); ly = np.asarray(lr["y"])
                chk(set(lp.tolist()) <= tr and not set(lp.tolist()) & te, f"{tag}|f{o}: level-1 rows outside the outer-training photos")
                chk(set(lc.tolist()) == set(tau_conds), f"{tag}|f{o}: level-1 conditions {sorted(set(lc.tolist()))} != expected {sorted(tau_conds)}")
                chk(len(lp) == len(tr) * len(tau_conds) * 2, f"{tag}|f{o}: {len(lp)} level-1 rows, expected {len(tr) * len(tau_conds) * 2}")
                chk(r.get("tau_conds") == tau_conds, f"{tag}|f{o}: recorded threshold conditions {r.get('tau_conds')} != {tau_conds}")
                chk(len(r.get("recipes_outer", {})) == 3 and len(r.get("recipes_inner", [])) == 12, f"{tag}|f{o}: recipes incomplete")
                if "-LOGO-" in variant:
                    chk(not set(r.get("train_photos", [])) & te and set(r.get("test_photos", [])) == te, f"{tag}: held-out generator photo in training")
                mk = np.asarray(fold) == o
                for m in EV.methods_of(variant):
                    try:
                        oof = np.asarray(EV.oof_of(r, m), float); t05, t10 = _thr_pairs(r, m)
                    except (KeyError, TypeError):
                        chk(False, f"{tag}|f{o}: records for {m} missing"); continue
                    chk(C.tau_rob(oof, ly, lc, 0.05) == t05 and C.tau_rob(oof, ly, lc, 0.10) == t10, f"{tag}|f{o}: recorded thresholds of {m} != frozen rule")
                    if f"dec|{m}|ROB05" in f:
                        sc = np.asarray(f[f"scores|{m}"], float)[mk]
                        chk(bool(np.array_equal(np.asarray(f[f"dec|{m}|ROB05"])[mk].astype(bool), sc >= t05)), f"{tag}|f{o}: stored decisions of {m} != score >= tau05")
    return {"pass": not fails, "failures": fails[:200], "n_failures": len(fails), "n_checks": n}


# ------------------------------------------------------------------------------------------------ freeze (T4)
def _canon(obj):
    return json.dumps(obj, indent=1, sort_keys=True, default=str)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_hashes(out_dir, exclude=("freeze.json", "freeze.sha256", "freeze.json.tmp", "run_log.json")):   # run_log is appended after the freeze
    d = Path(out_dir)
    return {p.relative_to(d).as_posix(): sha_file(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name not in exclude}


def write_freeze(out_dir, content):
    """Write-once: identical content -> no-op; different content -> refused. Adds the hash of every file in out_dir."""
    out = Path(out_dir); fp, sp = out / "freeze.json", out / "freeze.sha256"
    obj = dict(content); obj["files"] = tree_hashes(out)
    text = _canon(obj)
    if fp.exists():
        if fp.read_text(encoding="utf-8") != text:
            raise RuntimeError("freeze.json exists with DIFFERENT content: the F3 results are locked and cannot be changed")
    else:
        tmp = out / "freeze.json.tmp"
        tmp.write_text(text, encoding="utf-8"); tmp.replace(fp)
    h = sha_file(fp)
    if sp.exists() and sp.read_text().strip() != h:
        raise RuntimeError("freeze.sha256 differs from freeze.json")
    if not sp.exists():
        sp.write_text(h)
    return h


def require_freeze(out_dir):
    out = Path(out_dir); fp, sp = out / "freeze.json", out / "freeze.sha256"
    if not (fp.exists() and sp.exists()):
        raise PermissionError("no F3 freeze: C/X stay closed")
    if sha_file(fp) != sp.read_text().strip():
        raise PermissionError("freeze.json changed after locking")
    fz = json.loads(fp.read_text(encoding="utf-8"))
    for rel, h in fz["files"].items():
        p = out / rel
        if not p.is_file() or sha_file(p) != h:
            raise PermissionError(f"frozen file changed or missing: {rel}")
    return fz


def assert_cx_allowed(out_dir):
    """C/X (validation, FLUX) may only be opened after a verified freeze; the C/X stage itself needs a separate approval."""
    return require_freeze(out_dir)
