"""AAWF-F3 T0(b) pre-execution check (P6, approved 2026-12-01; B7 by option C, user decision 2026-12-01). Fits nothing. The checker
functions are pure; collect_real_inputs() reads the run-3 manifests, the review records and directory names, and status() calls it only
once a custodian B7 record exists. This module NEVER opens the restricted test-split list.

Registered requirement (unchanged): design v5 §6.1 T0 (b) "Test-candidate ids are absent"; §3 "the 28 test candidates, which have no
stored features: the package asserts their absence and refuses any id from frozen_test_split.json". B7 is that registered id-list
comparison. It is MANDATORY and is performed ONLY by an authorised data custodian (custodian/b7_custodian_check.py, pinned below;
procedure docs/AAWF_F3_T0B_B7_CUSTODIAN_PROCEDURE.md), who discloses only the number of ids checked, the aggregate overlap count and
PASS / FAIL in an approved verification record (B7_RECORD_PATH). T0(b) is PASS only if B1-B6 pass on the real inputs AND that record is
valid, bound to the real experiment ids and reports PASS. No record -> PENDING (blocks F3). Synthetic tests are never T0(b) evidence.

Checks (inputs, expected output, pass condition):
  B1 partition       S photos of the frozen R3-D9 partition (run-3 manifests)          119 photos; split "training"; generator in TRAIN_GENS;
                                                                                         unique groups; A/F/V sample ids present
  B2 pairing         manifest rows of the S photos (A row via paired_with; V row)       every S photo's A and V rows exist; a split field present
                                                                                         on them equals "training"; groups agree
  B3 disjointness    groups of S vs groups of every NON-training manifest row           0 shared groups (only the COUNT is computed and reported;
                                                                                         no non-training id is stored or written)
  B4 review records  file lists of the F1 / F2 review records (T0(a) inputs)           feature sets only S, C, X, E; no path component naming a
                                                                                         test / reserved set; no test-split file listed
  B5 feature dirs    directory NAMES under features/ and features_op/ (nothing opened)  subset of {S, C, X, E}
  B6 code guards     core.guard_path, R3-D9 partition guard, F3 child audit (synthetic)  the test-split file path is refused by guard_path and by
                                                                                         the audit; a non-training row is refused by the guard
  B7 id-list rule    custodian verification record (the custodian alone reads the       record valid (fields, approval, pinned script, registered
                     restricted list)                                                    rule), experiment-id hash and count equal the real ones,
                                                                                         overlap 0 and result PASS
"""
from __future__ import annotations

import json
from pathlib import Path

from aawf_f3 import core as K

N_S = 119
FEATURE_SETS = {"S", "C", "X", "E"}
FORBIDDEN_COMPONENTS = {"test", "t", "tests", "test_candidates", "testcand", "reserved", "heldout_test"}
FORBIDDEN_NAMES = ("frozen_test_split", "test_split")
# B7 (user decision 2026-12-01, option C): the registered id-list comparison, performed by an authorised data custodian.
ID_LIST_RULE = "CUSTODIAN_RECORD"
CHECK_IDS = ("B1", "B2", "B3", "B4", "B5", "B6")
REGISTERED_RULE = {"text": "the package asserts their absence and refuses any id from frozen_test_split.json; Test-candidate ids are absent.",
                   "reference": "docs/AAWF_F3_DEGRADATION_AWARE_DESIGN.md v5 §3 (Notes on the inputs) and §6.1 T0 (b)",
                   "design_sha256": "d37a044b7634982879d8e4fd77192004b9f2f03cea3cf71bd76a431be50133ba"}
B7_SCRIPT_PATH = "experiments/aawf_f3/custodian/b7_custodian_check.py"
B7_SCRIPT_SHA256 = "bb0a66b3fca8ac49e6998a6f72fc3648dc68582952b86398bfa5f0021bc17ece"
B7_RECORD_PATH = "experiments/aawf_f3/t0b_b7/b7_verification_record.json"     # written ONLY by the custodian (does not exist)
DISCLOSURE_STATEMENT = ("I confirm that no individual restricted id, file name, list content, list size, list hash or other test-split "
                        "information was disclosed in this record or elsewhere; only the number of ids checked, the aggregate overlap count "
                        "and PASS / FAIL are reported.")
RECORD_TEMPLATE = {
    "record_type": "AAWF-F3 T0(b) B7 custodian verification",
    "verification_date": "YYYY-MM-DD (custodian)",
    "verifier_role": "authorised data custodian role (custodian)",
    "registered_rule": REGISTERED_RULE,
    "procedure": "docs/AAWF_F3_T0B_B7_CUSTODIAN_PROCEDURE.md",
    "procedure_script_path": B7_SCRIPT_PATH,
    "procedure_script_sha256": "(filled by the script)",
    "experiment_ids_definition": "the 119 S photo groups and their A, F, V sample ids (aawf_f3.t0b.experiment_ids), unique",
    "experiment_ids_sha256": "(filled by the script)",
    "n_ids_checked": None,
    "overlap_count": None,
    "result": "(filled by the script: PASS or FAIL)",
    "check_performed_utc": "(filled by the script)",
    "no_restricted_disclosure_confirmed": False,
    "disclosure_statement": DISCLOSURE_STATEMENT,
    "custodian_approved": False,
    "approval_date": "YYYY-MM-DD (custodian)",
}
RECORD_KEYS = frozenset(RECORD_TEMPLATE)


# ------------------------------------------------------------------------------------------------ B7 helpers (used by the custodian script)
def experiment_ids(photos):
    """The F3 experiment ids subject to B7: every S photo group and its A, F, V sample ids (unique, sorted). Non-restricted."""
    out = set()
    for p in photos:
        out.add(str(p["group"]))
        for t in ("A", "F", "V"):
            out.add(str(p["sid"][t]))
    return sorted(out)


def experiment_ids_sha256(ids):
    import hashlib
    return hashlib.sha256("\n".join(sorted(set(map(str, ids)))).encode("utf-8")).hexdigest()


def restricted_ids(obj):
    """Every id-like value in a parsed JSON object, at any depth: string and integer values and dict keys (conservative; booleans and
    floats ignored). Used ONLY inside the custodian script; the result is never printed or stored."""
    out, stack = set(), [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            for k, v in x.items():
                out.add(str(k)); stack.append(v)
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif isinstance(x, str):
            if x.strip():
                out.add(x.strip())
        elif isinstance(x, int) and not isinstance(x, bool):
            out.add(str(x))
    return out


def _forms(x):
    """Comparison forms of one id: the exact text, its file-name stem, and the integer part of a 'coco:<n>' group id."""
    x = str(x).strip()
    f = {x}
    stem = x.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if stem:
        f.add(stem)
    for v in list(f):
        if v.lower().startswith("coco:") and v[5:].isdigit():
            f.add(str(int(v[5:])))
        elif v.isdigit():
            f.add(str(int(v)))
    return f


def overlap_count(exp_ids, restricted):
    """Number of experiment ids that match any restricted id in any comparison form (the registered 'refuses any id' rule)."""
    rforms = set()
    for r in restricted:
        rforms |= _forms(r)
    return sum(1 for e in set(map(str, exp_ids)) if _forms(e) & rforms)


def validate_b7_record(rec, real_ids):
    """B7 evidence check. -> {"pass": True | False | None, "detail"}. None = no record (PENDING). The record carries only aggregates."""
    import re
    if rec is None:
        return {"pass": None, "detail": "no custodian B7 verification record: PENDING"}
    problems = []
    if not isinstance(rec, dict):
        return {"pass": False, "detail": ["record is not a JSON object"]}
    if set(rec) != RECORD_KEYS:
        problems.append(f"fields differ from the template (extra {sorted(set(rec) - RECORD_KEYS)}, missing {sorted(RECORD_KEYS - set(rec))})")
    g = rec.get
    if g("record_type") != RECORD_TEMPLATE["record_type"]:
        problems.append("record_type")
    for k in ("verification_date", "approval_date"):
        if not (isinstance(g(k), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", g(k))):
            problems.append(f"{k} must be YYYY-MM-DD")
    role = g("verifier_role")
    if not isinstance(role, str) or not role.strip() or role == RECORD_TEMPLATE["verifier_role"]:
        problems.append("verifier_role missing")
    if g("registered_rule") != REGISTERED_RULE:
        problems.append("registered_rule differs from the registered rule")
    if g("procedure_script_path") != B7_SCRIPT_PATH or g("procedure_script_sha256") != B7_SCRIPT_SHA256:
        problems.append("procedure script differs from the pinned custodian script")
    if g("procedure") != RECORD_TEMPLATE["procedure"] or g("experiment_ids_definition") != RECORD_TEMPLATE["experiment_ids_definition"]:
        problems.append("procedure / experiment-id definition differs")
    if g("disclosure_statement") != DISCLOSURE_STATEMENT or g("no_restricted_disclosure_confirmed") is not True:
        problems.append("no-disclosure confirmation missing")
    if g("custodian_approved") is not True:
        problems.append("record not approved by the custodian")
    n, ov, res = g("n_ids_checked"), g("overlap_count"), g("result")
    if not (isinstance(n, int) and not isinstance(n, bool)) or not (isinstance(ov, int) and not isinstance(ov, bool)) or ov < 0 or n <= 0 or ov > n:
        problems.append("n_ids_checked / overlap_count invalid")
    elif res not in ("PASS", "FAIL") or (res == "PASS") != (ov == 0):
        problems.append("result inconsistent with overlap_count")
    if real_ids is None:
        problems.append("real experiment ids unavailable")
    elif g("experiment_ids_sha256") != experiment_ids_sha256(real_ids) or n != len(set(real_ids)):
        problems.append("record not bound to the real experiment ids (hash / count differ)")
    if problems:
        return {"pass": False, "detail": problems}
    return {"pass": res == "PASS", "detail": {"verification_date": g("verification_date"), "verifier_role": role, "n_ids_checked": n,
                                              "overlap_count": ov, "result": res}}


def read_b7_record(path=None):
    p = Path(path) if path else K.ROOT / B7_RECORD_PATH
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return "unreadable"


def _res(ok, detail):
    return {"pass": bool(ok), "detail": detail}


def check_partition(photos):
    if photos is None:
        return _res(False, "missing input: S photos")
    bad = [i for i, p in enumerate(photos) if p.get("split") != "training" or p.get("gen") not in K.TRAIN_GENS]
    groups = [p.get("group") for p in photos]
    sid_missing = [i for i, p in enumerate(photos) if not all((p.get("sid") or {}).get(t) for t in ("A", "F", "V"))]
    ok = len(photos) == N_S and not bad and len(set(groups)) == len(groups) and None not in groups and not sid_missing
    return _res(ok, {"n_photos": len(photos), "expected": N_S, "rows_outside_training_or_gens": len(bad), "duplicate_groups": len(groups) - len(set(groups)),
                     "photos_without_A_F_V_ids": len(sid_missing)})


def check_pairing(man_rows, vae_rows, photos):
    if man_rows is None or vae_rows is None or photos is None:
        return _res(False, "missing input: manifest rows / VAE rows / S photos")
    by_sid = {r.get("sample_id"): r for r in man_rows}
    vae_by_sid = {v.get("sample_id"): v for v in vae_rows}
    problems = {"A_row_missing": 0, "V_row_missing": 0, "split_contradiction": 0, "group_mismatch": 0}
    split_field_absent = 0
    for p in photos:
        sid = p.get("sid") or {}
        a, f, v = by_sid.get(sid.get("A")), by_sid.get(sid.get("F")), vae_by_sid.get(sid.get("V"))
        if a is None:
            problems["A_row_missing"] += 1
        if v is None:
            problems["V_row_missing"] += 1
        for r in (a, f, v):
            if r is None:
                continue
            if "split" not in r:
                split_field_absent += 1
            elif r["split"] != "training":
                problems["split_contradiction"] += 1
            if "group_id" in r and r["group_id"] != p.get("group"):
                problems["group_mismatch"] += 1
    return _res(not any(problems.values()), {**problems, "rows_without_split_field (recorded, not failing)": split_field_absent})


def check_disjoint(man_rows, photos):
    if man_rows is None or photos is None:
        return _res(False, "missing input: manifest rows / S photos")
    s_groups = {p.get("group") for p in photos}
    f_rows = [r for r in man_rows if r.get("image_class") == "F"]
    if not f_rows or any("split" not in r or "group_id" not in r for r in f_rows):
        return _res(False, "inconsistent metadata: F rows without split or group_id (the partition relies on both)")
    other = {r["group_id"] for r in man_rows if "split" in r and "group_id" in r and r["split"] != "training"}
    shared = len(s_groups & other)
    return _res(shared == 0, {"S_groups": len(s_groups), "non_training_groups": len(other), "shared_groups": shared,
                              "rows_without_split_or_group (not used)": sum(1 for r in man_rows if "split" not in r or "group_id" not in r)})


def _record_files(rec):
    if rec is None:
        return None
    files = rec.get("files") if isinstance(rec, dict) else None
    if isinstance(files, list):
        files = {r.get("path") or r.get("file"): r.get("sha256") for r in files}
    return files if isinstance(files, dict) else None


def check_review_records(f1_rec, f2_rec):
    out, ok = {}, True
    for name, rec in (("F1", f1_rec), ("F2", f2_rec)):
        files = _record_files(rec)
        if files is None:
            out[name] = "missing input or inconsistent metadata (no file list)"; ok = False; continue
        sets, bad = set(), []
        for rel in files:
            if not isinstance(rel, str) or not rel:
                bad.append(repr(rel)); continue
            parts = rel.replace("\\", "/").split("/")
            if parts[0] in ("features", "features_op"):
                if len(parts) < 3:
                    bad.append(rel); continue
                sets.add(parts[1])
                if parts[1] not in FEATURE_SETS:
                    bad.append(rel)
            if any(x.lower() in FORBIDDEN_COMPONENTS for x in parts[:-1]) or any(n in parts[-1].lower() for n in FORBIDDEN_NAMES):
                bad.append(rel)
        out[name] = {"files": len(files), "feature_sets": sorted(sets), "violations": len(bad)}
        ok = ok and not bad and bool(sets) and sets <= FEATURE_SETS
    return _res(ok, out)


def check_feature_dirs(listing):
    """listing: {"F1/features": [names], "F2/features_op": [names]} (directory names only)."""
    if not listing or any(v is None for v in listing.values()):
        return _res(False, "missing input: feature directory listing")
    extra = {k: sorted(set(v) - FEATURE_SETS) for k, v in listing.items()}
    return _res(not any(extra.values()) and all("S" in v for v in listing.values()), {"names": {k: sorted(v) for k, v in listing.items()},
                                                                                     "unexpected": extra})


def check_guards():
    """Synthetic only: no real path is opened (guard_path resolves the path string; the audit classifies a string)."""
    from aawf_f3 import safety as SF, f3run as F3
    res = {}
    try:
        K.guard_path(K.ROOT / "data" / "frozen_test_split.json"); res["guard_path_refuses_test_split"] = False
    except PermissionError:
        res["guard_path_refuses_test_split"] = True
    roots = SF.f3_read_roots(F3.OUT)
    res["audit_refuses_test_split"] = not SF.classify_read(K.ROOT / "data" / "x" / "frozen_test_split.json", roots)[0]
    M = K.load_frozen()
    try:
        M["K9"].guard([{"group": "synthetic:0", "split": "test", "gen": K.TRAIN_GENS[0]}], "training", K.TRAIN_GENS)
        res["partition_guard_refuses_non_training_row"] = False
    except AssertionError:
        res["partition_guard_refuses_non_training_row"] = True
    return _res(all(res.values()), res)


def run_checks(inputs, kind="software test (synthetic fixtures)"):
    """inputs: {"photos", "man_rows", "vae_rows", "f1_review", "f2_review", "feature_dirs", "b7_record"} (any may be None = missing;
    b7_record None = no custodian record -> B7 PENDING).
    -> {"checks": {B1..B7}, "structural_pass", "status": PASS | FAIL | PENDING, "kind"}."""
    g = inputs.get
    checks = {"B1": check_partition(g("photos")), "B2": check_pairing(g("man_rows"), g("vae_rows"), g("photos")),
              "B3": check_disjoint(g("man_rows"), g("photos")), "B4": check_review_records(g("f1_review"), g("f2_review")),
              "B5": check_feature_dirs(g("feature_dirs")), "B6": check_guards()}
    structural = all(checks[c]["pass"] for c in CHECK_IDS)
    b7rec = g("b7_record")
    real_ids = experiment_ids(g("photos")) if checks["B1"]["pass"] else None          # ids only from a valid partition
    checks["B7"] = (validate_b7_record(None if b7rec == "unreadable" else b7rec, real_ids) if b7rec != "unreadable"
                    else {"pass": False, "detail": ["B7 record unreadable"]})
    if not structural or checks["B7"]["pass"] is False:
        status = "FAIL"
    elif checks["B7"]["pass"] is None:
        status = "PENDING"
    else:
        status = "PASS"
    return {"gate": "T0(b)", "kind": kind, "checks": checks, "structural_pass": structural, "id_list_rule": ID_LIST_RULE, "status": status,
            "failed": [c for c in (*CHECK_IDS, "B7") if checks[c]["pass"] is False]}


def collect_real_inputs():
    """The final experiment inputs for an ACTUAL T0(b) check (run-3 manifests as in inputs.s_photos, the two review records, the names of
    the feature directories, the custodian B7 record). Called by status() only when a custodian record exists. Never the restricted list."""
    import tarfile
    from aawf_f3 import inputs as IN
    M = K.load_frozen()
    with tarfile.open(K.RUN3_GPU_TAR) as t:
        G = {m.name: t.extractfile(m).read() for m in t if m.isfile() and m.name in ("manifests/f2_pilot_manifest.jsonl", "manifests/f2_vae_control.jsonl")}
    man = [json.loads(x) for x in G["manifests/f2_pilot_manifest.jsonl"].decode().splitlines() if x.strip()]
    vae = [json.loads(x) for x in G["manifests/f2_vae_control.jsonl"].decode().splitlines() if x.strip()]
    S, _, _ = M["K9"].partition(M["K9"].photos_from_manifests(man, vae))
    listing = {"F1/features": sorted(q.name for q in (K.F1_DIR / "features").iterdir() if q.is_dir()),
               "F2/features_op": sorted(q.name for q in (K.F2_DIR / "features_op").iterdir() if q.is_dir())}
    return {"photos": S, "man_rows": man, "vae_rows": vae, "f1_review": json.loads(Path(K.F1_REVIEW_RECORD).read_text(encoding="utf-8")),
            "f2_review": json.loads(Path(K.F2_REVIEW_RECORD).read_text(encoding="utf-8")), "feature_dirs": listing, "_s_photos_fn": IN.s_photos.__name__,
            "b7_record": read_b7_record()}


def status(record_path=None):
    """-> (status, reason, result or None). Without a custodian B7 record: PENDING, reading nothing else. With one: the ACTUAL T0(b) check
    on the final experiment inputs (B1-B6 + B7 record validation)."""
    if read_b7_record(record_path) is None:
        return ("PENDING", "B7 (registered id-list comparison) not yet verified by the authorised data custodian: no verification record at "
                f"{B7_RECORD_PATH}. B1-B6 implemented and tested on synthetic fixtures only; no actual T0(b) check has been run", None)
    r = run_checks(collect_real_inputs(), kind="actual (final experiment inputs)")
    return r["status"], "; ".join(f"{c}: {r['checks'][c]['pass']}" for c in (*CHECK_IDS, "B7")), r
