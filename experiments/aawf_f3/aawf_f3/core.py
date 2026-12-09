"""AAWF-F3 core: frozen configuration (design v5), frozen-code loader, protected-data guards, fit guard, environment pin.

Nothing in this module fits a model.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]                      # repository root (laptop layout)

# ------------------------------------------------------------------------------------------------ frozen inputs and code
F2_PACKAGE = ROOT / "experiments" / "aawf_f2" / "dist" / "aawf_f2_package.zip"
if not F2_PACKAGE.exists():                                      # packaged layout: <pkg>/frozen/aawf_f2_package.zip
    F2_PACKAGE = Path(__file__).resolve().parents[1] / "frozen" / "aawf_f2_package.zip"
F2_PACKAGE_SHA256 = "027a427e3e012ec5d8414704ec6af079af3be10c8b6f24cbce938af34f448703"
F1_DIR = ROOT / "data" / "incoming" / "aawf_fusion_p1"          # ONLY authorised F1 input folder (design v5 §3)
F2_DIR = ROOT / "data" / "incoming" / "aawf_fusion_p2"          # stored F2 outputs (T2 targets, E4 measurements)
F1_REVIEW_RECORD = ROOT / "data" / "colab_runs" / "aawf_f1_review" / "review_record.json"
F2_REVIEW_RECORD = ROOT / "data" / "colab_runs" / "aawf_f2_review" / "review_record.json"
RUN3_GPU_TAR = ROOT / "data" / "incoming" / "run3_validation" / "work_state_gpu.tar"   # manifests only (photo partition)
REFUSED_DIRS = [ROOT / "data" / "incoming" / "aawf_fusion_p1(1)"]                     # byte-identical duplicate; never read
APPROVALS_DIR = ROOT / "experiments" / "aawf_f3" / "approvals"

# ------------------------------------------------------------------------------------------------ design constants (v5)
SEEDS = [0, 1, 2]
K_TRAIN = ["clean", "blur0.4", "blur0.8", "jpeg60", "jpeg80", "down0.5", "down0.75", "up1.5", "noise2", "noise4"]
K_UNK = ["blur0.6", "jpeg70", "down0.6", "noise3", "blur0.4+jpeg70", "down0.75+jpeg60", "noise2+jpeg80", "blur0.8+down0.75"]
RESERVED_PATTERNS = ["blur1", "blur2", "webp", "social"]         # reserved conditions: no stored features; requests refused
FAMILIES = {"blur": ["blur0.4", "blur0.8"], "resize": ["down0.5", "down0.75", "up1.5"], "jpeg": ["jpeg60", "jpeg80"], "noise": ["noise2", "noise4"]}
TRAIN_GENS = ["pixart_sigma_512", "sd35_medium", "sdxl_base_1_0"]
DA_DETECTORS = ["D1", "D2"]                                       # degradation-aware heads (CLIP-F2, DINOv2-F2); D3 stays clean-trained
COMPARATOR = "RF@0.05"                                            # primary fused score; operating point ROB05 (stored key RF@0.05|ROB05)
OPERATING_POINT = "ROB05"
REFERENCE_KEYS = ["RF@0.05|ROB05", "RF|ROB05", "RF|ROB10"]
B_BOOT = 2000

ARMS = {
    "B": {"train_conds": ["clean"], "selection": "f1_clean_auc", "role": "primary comparator B-RF05 (= stored F2 RF@0.05|ROB05)"},
    "D": {"train_conds": list(K_TRAIN), "selection": "f1_clean_auc", "role": "primary treatment D-RF05"},
    "D_half": {"train_conds": list(K_TRAIN), "selection": "f1_clean_auc", "clean_weight": 0.5, "role": "secondary clean-weighting sensitivity"},
    "B_pool": {"train_conds": ["clean"], "selection": "pooled_ktrain_auc", "role": "selection-rule sensitivity (new configuration, not F2)"},
    "D_pool": {"train_conds": list(K_TRAIN), "selection": "pooled_ktrain_auc", "role": "selection-rule sensitivity"},
}

PINNED_ENV = {"python": "3.13.18", "numpy": "2.4.6", "scikit-learn": "1.6.1", "scipy": "1.16.3"}   # F2 run (f2_report.json)

CRITERIA = {   # verbatim numbers of design v5 §6 (G1-G3 unchanged since v1/v2; secondaries as clarified in v3)
    "G1": {"min_mean_delta_min_tpr": 0.10, "ci_lower_gt": 0.0, "every_seed_min_delta": 0.05, "holm_H1": True, "alpha_fw": 0.05},
    "G2": {"max_mean_wfpr": 0.10, "max_seed_wfpr": 0.125, "max_mean_increase": 0.08},
    "G3": {"clean_auc_ni_margin": -0.02},
    "G4": {"min_mean_worst_auc": 0.85, "max_drop_vs_B": 0.01},
    "G5": {"max_mean_unk_wfpr": 0.12, "min_mean_delta_unk_min_tpr": 0.10, "ci_lower_gt": 0.0, "every_seed_min_delta": 0.05},
    "G6": {"max_family_fpr": 0.15, "min_tpr_not_below_B": True},
    "G7": {"min_auc": 0.85, "max_wfpr": 0.15},
    "G8": {"holm": True}, "G9": {"holm": True},
    "G10": {"max_pooled_ece": 0.05, "max_condition_ece": 0.10},
}


def config():
    return {"version": "aawf_f3_cpu_v1_prep", "design": "docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md (v5)",
            "f2_package_sha256": F2_PACKAGE_SHA256, "seeds": SEEDS, "K_train": K_TRAIN, "K_unk": K_UNK,
            "reserved_patterns": RESERVED_PATTERNS, "families": FAMILIES, "arms": ARMS, "comparator": COMPARATOR,
            "operating_point": OPERATING_POINT, "reference_keys": REFERENCE_KEYS, "pinned_env": PINNED_ENV,
            "criteria": CRITERIA, "bootstrap_B": B_BOOT, "gate": {"value": 0.65, "measured": 0.8345, "status": "FAIL (unchanged)"}}


def config_sha256():
    return hashlib.sha256(json.dumps(config(), sort_keys=True, indent=1).encode()).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ frozen code loader
_FROZEN = {}


def load_frozen(cache_dir=None):
    """Extract the hash-verified frozen F2 package (contains aawf_f1, aawf_f2, aawf_r3d9, aawf_r3d8) and import from it.
    Returns the module dict. Refuses a package whose sha256 differs."""
    if _FROZEN:
        return _FROZEN
    got = sha_file(F2_PACKAGE)
    if got != F2_PACKAGE_SHA256:
        raise RuntimeError(f"frozen F2 package hash mismatch: {got}")
    cache = Path(cache_dir) if cache_dir else ROOT / "experiments" / "aawf_f3" / "_frozen_cache" / F2_PACKAGE_SHA256[:12]
    if not (cache / ".extracted").exists():
        cache.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(F2_PACKAGE) as z:
            z.extractall(cache)
        (cache / ".extracted").write_text(F2_PACKAGE_SHA256)
    for name in list(sys.modules):          # never mix with the working-tree copies of the same packages
        if name.split(".")[0] in ("aawf_f1", "aawf_f2", "aawf_r3d9", "aawf_r3d8"):
            del sys.modules[name]
    sys.path.insert(0, str(cache))
    mods = {k: importlib.import_module(v) for k, v in {"F1": "aawf_f1.core", "FU": "aawf_f1.fusion", "RN1": "aawf_f1.runner",
                                                        "C": "aawf_f2.core", "PL": "aawf_f2.pipeline", "RN2": "aawf_f2.runner",
                                                        "ES": "aawf_f2.estim", "K9": "aawf_r3d9.core"}.items()}
    for m in mods.values():
        assert str(cache) in (m.__file__ or ""), f"{m.__name__} not imported from the frozen package"
    _FROZEN.update(mods)
    return _FROZEN


# ------------------------------------------------------------------------------------------------ protected data guard
PROTECTED_SETS = {"C", "X", "E"}


def guard_path(p, stage="pre_freeze"):
    """Refuse the duplicate folder always; refuse validation/FLUX/TGIF feature or result paths before a verified freeze."""
    p = Path(p).resolve()
    if any(n in p.name.lower() for n in ("frozen_test_split", "test_split")):         # P6 (T0(b), B6): the test-split id list is never read
        raise PermissionError(f"refused path (reserved test-split id list): {p}")
    for r in REFUSED_DIRS:
        if str(p).startswith(str(r.resolve())):
            raise PermissionError(f"refused path (unreviewed duplicate): {p}")
    parts = set(p.parts)
    if stage != "post_freeze" and (parts & {"C", "X", "E"} and ("features" in parts or "features_op" in parts)):
        raise PermissionError(f"protected set refused before freeze: {p}")
    if stage != "post_freeze" and p.name.split("_")[0] in ("C", "X", "E") and p.suffix == ".json":
        raise PermissionError(f"protected-set result refused before freeze: {p}")
    return p


def check_condition(c):
    if any(r in c for r in RESERVED_PATTERNS):
        raise ValueError(f"reserved condition refused: {c}")
    if c not in K_TRAIN + K_UNK:
        raise ValueError(f"unknown condition: {c}")
    return c


# ------------------------------------------------------------------------------------------------ fit guard
class FittingNotApproved(PermissionError):
    pass


# P6 correction C1 (approved 2026-12-01): every fitting operation has its OWN complete validator; a record that merely exists is never
# sufficient. Operations without a registered validator are refused. Validators are resolved lazily ("module:function") because the
# stage modules import this module. "context" (optional) is an additional run-time check required for every real model factory
# (FitGuard, the SD3 propensity factory) and for real S feature loading: for f3_experiment, an active orchestrated execution.
OPERATIONS = {
    "t1_env_probe": {"validator": "aawf_f3.core:_validate_probe_record", "output_folder": "data/f3_runs/env_probe", "max_executions": 1},
    "t2_reproduction": {"validator": "aawf_f3.t2run:validate_approval", "output_folder": "data/f3_runs/t2", "max_executions": 1},
    "f3_integration_check": {"validator": None, "output_folder": "data/f3_runs/integration_check", "max_executions": 1,
                             "refusal": "superseded by attempt 2 (attempt 1 executed 2026-12-01; record preserved, never accepted again)"},
    "f3_integration_check_attempt2": {"validator": "aawf_f3.integration:validate_approval", "output_folder": "data/f3_runs/integration_check/attempt2",
                                      "max_executions": 1},
    "f3_experiment": {"validator": "aawf_f3.f3run:validate_approval", "context": "aawf_f3.f3run:require_execution_context",
                      "output_folder": "data/f3_runs/experiment", "max_executions": 1},
}
# P6 correction C2: approval records that have been USED are refused for ever (by the sha256 of the record bytes). This list is part of
# the package source, so it survives process restarts; the records themselves are preserved unchanged. A new F3 approval is consumed
# through the persistent approval ledger (aawf_f3.safety), which is checked here as well.
CONSUMED_APPROVALS = {
    "21bcbb19d30668cbfe909ebb42829e9dda245609cdf123f7ddf167f75c27e9b8": ("t1_env_probe", "T1 probe executed 2026-11-30"),
    "abf50412d1dbfaa37e59432a4588f8a954409bb86220ba2ae0c08241aae3b1fe": ("t2_reproduction", "T2 executed 2026-11-30 (PASS at decision level)"),
    "7abec507db826a362d2de3fa1732da32326cf2fe7481f69202a998b4470e68f1": ("f3_integration_check", "attempt 1 executed 2026-12-01 (INTEGRATION FAIL, 0 fits)"),
    "0788722e55a6e25be3cfd593e2994bcfaa1300952094a6808fa5354ada7e2f13": ("f3_integration_check_attempt2", "attempt 2 executed 2026-12-01 (INTEGRATION PASS)"),
}


def _resolve(ref):
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def _validate_probe_record(rec):
    """T1 probe validator: the record must name the implemented plan (as aawf_f3.probe.require_probe_approval)."""
    P = importlib.import_module("aawf_f3.probe")
    if rec.get("plan_sha256") != P.plan_sha256():
        raise FittingNotApproved(f"approval record plan_sha256 {rec.get('plan_sha256')} != plan {P.plan_sha256()}")
    return rec


def approval_record_sha256(operation):
    p = APPROVALS_DIR / f"{operation}.json"
    return sha_file(p) if p.is_file() else None


def require_fit_approval(operation):
    """Fitting approval for one operation (C1, C2):
    1. the operation must have a registered, complete validator (unknown or superseded operations are refused);
    2. the record approvals/<operation>.json must exist with operation, approved_by and date;
    3. the record must not be CONSUMED (CONSUMED_APPROVALS; for new records: the persistent approval ledger, aawf_f3.safety);
    4. the operation's own validator must accept it (spec / package / design hashes, configuration, output folder, execution limit, ...).
    Returns the record. Fits nothing."""
    op = OPERATIONS.get(operation)
    if op is None:
        raise FittingNotApproved(f"model fitting for '{operation}' is not a registered operation (no validator)")
    if op["validator"] is None:
        raise FittingNotApproved(f"operation '{operation}' is refused: {op.get('refusal', 'no validator')}")
    p = APPROVALS_DIR / f"{operation}.json"
    if not p.exists():
        raise FittingNotApproved(f"model fitting for '{operation}' is not approved (no {p.relative_to(ROOT)})")
    raw = p.read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    if rec.get("operation") != operation or not rec.get("approved_by") or not rec.get("date"):
        raise FittingNotApproved(f"approval record for '{operation}' incomplete")
    rsha = hashlib.sha256(raw).hexdigest()
    if rsha in CONSUMED_APPROVALS:
        raise FittingNotApproved(f"approval record for '{operation}' ({rsha[:12]}…) has been used and cannot be reused: "
                                 f"{CONSUMED_APPROVALS[rsha][1]}")
    from aawf_f3 import safety as SF                     # stdlib only
    SF.refuse_if_consumed(operation, rsha)
    return _resolve(op["validator"])(rec)


def require_fit_context(operation):
    """require_fit_approval plus the operation's run-time context check (f3_experiment: an active orchestrated execution).
    Used by every real model factory and by real S feature loading."""
    rec = require_fit_approval(operation)
    ctx = OPERATIONS[operation].get("context")
    if ctx:
        _resolve(ctx)(rec)
    return rec


STUB_MODULES = ("aawf_f3.testkit", "aawf_f3.tests_f3")


def is_registered_stub(factory):
    """A fit-free test stub: flagged is_stub AND defined in the package test modules (C4: a real factory cannot be relabelled a stub by
    setting the attribute). tests_f3 run as `python -m aawf_f3.tests_f3` has module name __main__; it is recognised by its module spec."""
    if not getattr(factory, "is_stub", False):
        return False
    mod = getattr(factory, "__module__", None) or type(factory).__module__
    if mod == "__main__":
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        mod = getattr(spec, "name", None)
    return mod in STUB_MODULES


class FitGuard:
    """Wraps a model factory. Real (sklearn) factories may only be used after require_fit_context(operation) (C1: the operation's full
    validator and, for f3_experiment, an active orchestrated execution); registered fit-free test stubs are always allowed."""

    def __init__(self, factory, operation=None):
        self.factory, self.operation = factory, operation
        if not is_registered_stub(factory):
            if operation is None:
                raise FittingNotApproved("real model factory requested without an operation name")
            require_fit_context(operation)

    def __call__(self, C):
        return self.factory(C)


def assert_guarded_factory(factory):
    """C4: the F3 level-0 code accepts only a FitGuard, a counting wrapper around an accepted factory, or a registered test stub.
    A raw (unguarded) model factory passed directly to aawf_f3.level0 / aawf_f3.pipeline is refused before any fit."""
    f, depth = factory, 0
    while depth < 5:
        if isinstance(f, FitGuard) or is_registered_stub(f):
            return True
        inner = getattr(f, "guarded", None)
        if inner is None:
            break
        f, depth = inner, depth + 1
    raise FittingNotApproved(f"unguarded model factory refused ({type(factory).__name__}): wrap it in core.FitGuard(factory, operation)")


# ------------------------------------------------------------------------------------------------ environment pin
def environment_report():
    import importlib.metadata as md
    got = {"python": platform.python_version()}
    for k in ("numpy", "scikit-learn", "scipy"):
        try:
            got[k] = md.version(k)
        except md.PackageNotFoundError:
            got[k] = None
    return {"pinned": PINNED_ENV, "installed": got, "matches": {k: got.get(k) == v for k, v in PINNED_ENV.items()},
            "all_match": all(got.get(k) == v for k, v in PINNED_ENV.items()), "platform": platform.platform(),
            "processor": platform.processor()}
