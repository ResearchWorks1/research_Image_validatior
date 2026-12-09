"""AAWF-F3 inputs: S-photo partition, S-scope hash verification, S feature loading. No model fitting.

Before a verified F3 freeze, only S-scope files are read: validation (C), FLUX (X) and TGIF (E) files are neither hashed
nor opened (core.guard_path). The reserved test photos have no stored features and are never referenced.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np

from aawf_f3 import core as K

PROTECTED_PREFIXES = ("C_", "X_", "E_")


def s_scope(rel):
    """True if a file (path relative to an incoming folder) belongs to the S scope (never C/X/E data or results)."""
    parts = Path(rel).parts
    if any(p in ("C", "X", "E") for p in parts):
        return False
    return not Path(rel).name.startswith(PROTECTED_PREFIXES)


def verify_inputs():
    """Hash every S-scope file of the F1 and F2 incoming folders against their review records; refuse the duplicate."""
    out = {}
    for name, d, rec in (("F1", K.F1_DIR, K.F1_REVIEW_RECORD), ("F2", K.F2_DIR, K.F2_REVIEW_RECORD)):
        files = json.loads(Path(rec).read_text(encoding="utf-8"))["files"]
        if isinstance(files, list):
            files = {r.get("path") or r.get("file"): r.get("sha256") for r in files}
        scope = {k: v for k, v in files.items() if s_scope(k)}
        bad = []
        for rel, want in scope.items():
            p = K.guard_path(Path(d) / rel)
            if not p.is_file() or K.sha_file(p) != want:
                bad.append(rel)
        out[name] = {"folder": str(Path(d).relative_to(K.ROOT)), "s_scope_files": len(scope), "excluded_protected": len(files) - len(scope),
                     "mismatches": bad, "ok": not bad}
    pk = K.sha_file(K.F2_PACKAGE)
    out["F2_package"] = {"sha256": pk, "ok": pk == K.F2_PACKAGE_SHA256}
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def s_photos():
    """S photos in F1/F2 order (photos_from_manifests + partition of the frozen R3-D9 code). Reads manifest metadata only;
    the non-S rows (validation, FLUX, test candidates) are discarded immediately and never used."""
    M = K.load_frozen()
    with tarfile.open(K.RUN3_GPU_TAR) as t:
        G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name in ("manifests/f2_pilot_manifest.jsonl", "manifests/f2_vae_control.jsonl")}
    man = [json.loads(l) for l in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if l.strip()]
    vae = [json.loads(l) for l in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if l.strip()]
    S, _, _ = M["K9"].partition(M["K9"].photos_from_manifests(man, vae))
    M["K9"].guard(S, "training", K.TRAIN_GENS)
    assert len(S) == 119, len(S)
    return S


def load_s_inputs(seed, operation="f3_experiment"):
    """FEAT, MEAS, MEASOP for set S and one crop seed, via the frozen F2 loader (F1 features + F2 E4 measurements, S only).
    P6 (C4): real S features are loaded only inside an approved, ACTIVE execution of the operation (core.require_fit_context: the
    operation's full validator, its unconsumed record and, for f3_experiment, a running orchestrator). Historical stages (dry run, T1,
    T2) are consumed and can no longer load them."""
    K.require_fit_context(operation)
    M = K.load_frozen()
    for p in (K.F1_DIR / "features" / "S", K.F2_DIR / "features_op" / "S"):
        K.guard_path(p)
    FEAT, MEAS, MEASOP = M["RN2"].load_inputs(str(K.F1_DIR), str(K.F2_DIR), "S", seed)
    for c in FEAT:
        K.check_condition(c)
    return FEAT, MEAS, MEASOP


def describe_inputs(FEAT, MEAS, MEASOP):
    rows = {}
    for c in FEAT:
        for v in FEAT[c]:
            for b in FEAT[c][v]:
                for t, x in FEAT[c][v][b].items():
                    rows[f"{c}|{v}|{b}|{t}"] = {"shape": list(x.shape), "finite": bool(np.isfinite(x).all())}
    return {"n_feature_arrays": len(rows), "all_finite": all(r["finite"] for r in rows.values()),
            "conditions": sorted(FEAT), "K_train_present": all(c in FEAT for c in K.K_TRAIN), "K_unk_present": all(c in FEAT for c in K.K_UNK),
            "types_in_K_train_clean": sorted(FEAT["clean"]["Vg"]["clip"]), "meas_shape": list(MEAS["clean"]["A"].shape),
            "measop_conditions": sorted(MEASOP), "arrays": rows}
