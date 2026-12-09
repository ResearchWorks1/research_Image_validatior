"""Run 3 recovery (approved 2026-11-22): preserve attempt 1 on the store, then reset ONE generator for regeneration.

preserve_attempt(sink, run_id, record, dest)
    record = resources/run3_attempt1_record.json: sha256 of every attempt-1 file in the store (taken from the
    copy imported and analysed on the laptop). Each store file is downloaded, its sha256 compared with the
    record (stop on any difference: the store no longer holds the analysed attempt 1), and copied to
    <run_id>/<dest>/<path> with a verified upload. Idempotent: verified copies are skipped. Nothing is deleted.
reset_generator(PR, key, n_units, reason, raw, emb_dir, marker)
    Marks the generator's f2gen units and its VAE-control unit as not done (append-only progress log), moves its
    local VM outputs aside (never deleted), deletes its cached prompt embeddings, and writes a marker so the
    reset happens exactly once. The new outputs then replace the generator's dataset archive on the store; the
    attempt-1 archive survives in the preserved copy.
"""
from __future__ import annotations
import glob
import json
import os
import shutil
import time

from . import progress, remote


class PreserveMismatch(RuntimeError):
    pass


def preserve_attempt(sink, run_id, record, dest, tmp_dir, log=print):
    os.makedirs(tmp_dir, exist_ok=True)
    out = {"dest": f"{run_id}/{dest}", "files": {}, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for rel, want in sorted(record["files"].items()):
        dst = f"{run_id}/{dest}/{rel}"
        cs = sink.checksum(dst)
        if cs and cs[0] == "sha256" and cs[1] == want:
            out["files"][rel] = "already preserved (verified)"; continue
        loc = os.path.join(tmp_dir, rel.replace("/", "__"))
        if not sink.get(f"{run_id}/{rel}", loc):
            if cs:                                        # source gone but a copy exists: verify the copy instead
                if not sink.get(dst, loc) or remote.local_digest(loc, "sha256") != want:
                    raise PreserveMismatch(f"{rel}: missing in the store and the preserved copy does not verify")
                out["files"][rel] = "source gone; preserved copy verified"; os.remove(loc); continue
            raise PreserveMismatch(f"{rel}: not found in the store")
        got = remote.local_digest(loc, "sha256")
        if got != want:
            os.remove(loc)
            raise PreserveMismatch(f"{rel}: store sha256 {got[:16]} != attempt-1 record {want[:16]} (store changed since the analysis)")
        rec = remote.put_verified(sink, loc, dst)
        os.remove(loc)
        out["files"][rel] = {"copied": True, "sha256": want, "verified": rec.get("verified")}
        log(f"preserved {rel}")
    return out


def reset_generator(PR, key, n_units, reason, raw, emb_dir, marker, label="attempt1", extra=None):
    """label names the superseded attempt in the record (PixArt: 'attempt1'; FLUX R3-D25: 'v9_attempt').
    extra: further fields stored in the reset record (e.g. the superseded attempt's measurements, decision, package)."""
    if os.path.exists(marker):
        done = json.load(open(marker))
        if key in done.get("resets", {}):
            return {"key": key, "status": "already reset", **done["resets"][key]}
    else:
        done = {"resets": {}}
    old_rows = PR.gather_done("f2gen", "rows")
    old_rej = PR.gather_done("f2gen", "rejects")
    rec = {"reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           f"{label}_made": sum(1 for r in old_rows if r.get("image_class") == "F" and r.get("generator") == key),
           f"{label}_rejects": sum(1 for r in old_rej if r.get("generator") == key),
           "forgotten_units": [], "moved": {}, "embeddings_deleted": 0, **(extra or {})}
    for k in range(n_units):
        if PR.forget("f2gen", (key, k), reason):
            rec["forgotten_units"].append(["f2gen", key, k])
    if PR.forget("f2vae", (key,), reason):
        rec["forgotten_units"].append(["f2vae", key])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for d in (os.path.join(raw, "f2", key), os.path.join(raw, "f2_vae_control", key)):
        if os.path.isdir(d):
            to = f"{d}__{label}_local_{stamp}"
            shutil.move(d, to); rec["moved"][d] = to
    for p in glob.glob(os.path.join(emb_dir, f"{key}_*.pt")):
        os.remove(p); rec["embeddings_deleted"] += 1
    done["resets"][key] = rec
    progress.atomic_write_json(marker, done)
    return {"key": key, "status": "reset", **rec}


# ------------------------------------------------------------------ R3-D24: retrying a CRASHED stage (proposed 2026-11-23)
APPROVAL_DIR = "decisions"            # <run_id>/decisions/<decision id>_approval.json on the store, written by the user


def approval_path(run_id, decision_id):
    return f"{run_id}/{APPROVAL_DIR}/{decision_id}_approval.json"


def crash_retry_allowed(stage, retry_flag, decisions, approvals, package_version, package_sha256):
    """A stage whose previous session was killed (no Python exception) is retried ONLY if ALL hold:
      * the user set RETRY_CRASHED = True for this run;
      * a decision in run3_decisions.json lists the stage under 'allows_retry_of_crashed_stages' and names this
        package version under 'package_version';
      * the user's approval record for that decision exists on the store, says approved, names the stage, and is
        bound to the sha256 of THIS package zip (a different/rebuilt package needs a new approval).
    Never changes the stage status: the crash stays in the stage's history. Returns (allowed, reason, decision_id)."""
    if not retry_flag:
        return False, "RETRY_CRASHED is False", None
    cands = [(k, d) for k, d in (decisions.get("decisions") or decisions).items()
             if isinstance(d, dict) and stage in (d.get("allows_retry_of_crashed_stages") or [])]
    if not cands:
        return False, f"no recorded decision allows retrying {stage}", None
    for k, d in cands:
        if d.get("package_version") != package_version:
            continue
        a = approvals.get(k)
        if not a:
            return False, f"{k}: no approval record on the store ({APPROVAL_DIR}/{k}_approval.json)", k
        if a.get("approved") is not True or stage not in (a.get("stages") or []):
            return False, f"{k}: approval record does not approve {stage}", k
        if a.get("package_sha256") != package_sha256 or a.get("package_version") != package_version:
            return False, f"{k}: approval is bound to another package (sha256 {str(a.get('package_sha256'))[:16]})", k
        return True, f"{k} approved {a.get('time')} for this package", k
    return False, f"decisions {[k for k, _ in cands]} are not for package {package_version}", None


# ------------------------------------------------------------------ R3-D25: one-time reset of a FINISHED generator (proposed 2026-11-24)
def reset_allowed(key, decisions, approvals, package_version, package_sha256):
    """A generator whose units are finished (e.g. v9 FLUX: 6/6 units, 0 accepted, 60 identical rejects) is reset for
    regeneration ONLY if a decision lists it under 'allows_reset_of_generators' for THIS package version, and the user's
    approval record for that decision (<run_id>/decisions/<id>_approval.json) says approved, names the generator and is
    bound to the sha256 of THIS package zip. The notebook adds its own conditions (snapshot, diagnostic, visual check)
    and reset_generator's marker makes the reset happen once. Returns (allowed, reason, decision_id)."""
    cands = [(k, d) for k, d in (decisions.get("decisions") or decisions).items()
             if isinstance(d, dict) and key in (d.get("allows_reset_of_generators") or [])]
    if not cands:
        return False, f"no recorded decision allows resetting {key}", None
    for k, d in cands:
        if d.get("package_version") != package_version:
            continue
        a = approvals.get(k)
        if not a:
            return False, f"{k}: no approval record on the store ({APPROVAL_DIR}/{k}_approval.json)", k
        if a.get("approved") is not True or key not in (a.get("generators") or []):
            return False, f"{k}: approval record does not approve resetting {key}", k
        if a.get("package_sha256") != package_sha256 or a.get("package_version") != package_version:
            return False, f"{k}: approval is bound to another package (sha256 {str(a.get('package_sha256'))[:16]})", k
        return True, f"{k} approved {a.get('time')} for this package", k
    return False, f"decisions {[k for k, _ in cands]} are not for package {package_version}", None
