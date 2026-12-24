"""AAWF-F3 execution safety (P6, approved 2026-12-01). STANDARD LIBRARY ONLY. Fits nothing, reads no project data.

C2  persistent approval ledger: data/f3_runs/_approval_ledger/<operation>__<record sha16>.json. The first orchestrated start creates the
    entry atomically (temporary file + os.link: exactly one caller can create it, never partially written); states RUNNING -> STOPPED | COMPLETED. A STOPPED or
    COMPLETED entry makes the approval record CONSUMED for ever (core.require_fit_approval refuses it). The ledger lives outside the
    output folder, so deleting outputs never resets consumption; the integrity checker flags any ledger without a valid approval.
C3  binding: the entry stores the output folder, spec sha256 and package sha256; a resume must match all three.
    Orchestrator lock: data/f3_runs/_approval_ledger/<operation>.lock, an OS byte-range lock (msvcrt / fcntl) held for the orchestrator's
    whole life and released by the OS when the process ends (also on a crash or power loss). A second orchestrator cannot start while
    one runs; children and production writers require the lock to be HELD BY ANOTHER PROCESS (= an orchestrated execution is active).
C6  F3 child file-access audit (sys.addaudithook): reads only on an allow-list (interpreter, package, frozen F2 package, S-scope inputs of
    the F1/F2 incoming folders, their review records, the run-3 manifest archive, the T2 outputs, the pinned design documents, the
    ledger, the output folder); C/X/E paths, the duplicate folder, the test-split file and everything else refused; writes ONLY inside
    the output folder (null device excepted). The first refusal writes an INVALID record and ends the process at once (os._exit(3)).

Failed starts and interruptions (documented in reports/AAWF_F3_P6_COMPLETION_REPORT.md):
  * refused before the ledger entry exists (approval, folder, lock, conflicting output): nothing is consumed;
  * controlled stop after the entry exists (verification failure, stop rule, changed protected artefacts, orchestrator error,
    evaluate / freeze failure): state STOPPED -> the approval is consumed; a new approval is needed;
  * uncontrolled interruption (process killed, Ctrl+C, power loss): state stays RUNNING, the OS releases the lock; rerunning the same
    command resumes the SAME execution (same folder, spec, package) under the unchanged P5 resume rule;
  * freeze written: state COMPLETED -> consumed.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from aawf_f3 import core as K

LEDGER_DIR = K.ROOT / "data" / "f3_runs" / "_approval_ledger"
STATES = ("RUNNING", "STOPPED", "COMPLETED")
TERMINATE_EXIT_CODE = 3


def _utc():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())


def _atomic_write(p, obj):
    p = Path(p)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------ approval ledger (C2, C3)
def ledger_path(operation, record_sha, ledger_dir=None):
    return Path(ledger_dir or LEDGER_DIR) / f"{operation}__{record_sha[:16]}.json"


def ledger_read(operation, record_sha, ledger_dir=None):
    p = ledger_path(operation, record_sha, ledger_dir)
    if not p.is_file():
        return None
    e = json.loads(p.read_text(encoding="utf-8"))
    if e.get("record_sha256") != record_sha or e.get("operation") != operation or e.get("state") not in STATES:
        raise K.FittingNotApproved(f"approval ledger entry {p.name} is inconsistent: explicit review required")
    return e


def refuse_if_consumed(operation, record_sha, ledger_dir=None):
    e = ledger_read(operation, record_sha, ledger_dir)
    if e is not None and e["state"] != "RUNNING":
        raise K.FittingNotApproved(f"approval record for '{operation}' ({record_sha[:12]}…) is consumed (ledger state {e['state']}: "
                                   f"{e.get('reason', '')}); a new approval is required")
    return e


def ledger_open(operation, record_sha, binding, ledger_dir=None):
    """Consume the approval for ONE execution. -> (entry, "created" | "resumed").
    created: atomic creation WITH its full content (written to a private temporary file, then os.link to the entry name, which fails if
             the entry exists): two concurrent callers cannot both create it, and no reader can see a partially written entry.
    resumed: only an existing RUNNING entry with an identical binding (output folder, spec, package). Resumes are serialised by the
             orchestrator lock (run() takes the lock before calling this)."""
    d = Path(ledger_dir or LEDGER_DIR)
    d.mkdir(parents=True, exist_ok=True)
    p = ledger_path(operation, record_sha, d)
    entry = {"operation": operation, "record_sha256": record_sha, **binding, "max_executions": 1, "state": "RUNNING",
             "created_utc": _utc(), "history": [{"utc": _utc(), "event": "started", "pid": os.getpid()}]}
    tmp = d / f"{p.name}.{os.getpid()}.new"
    tmp.write_text(json.dumps(entry, indent=1), encoding="utf-8")
    try:
        os.link(tmp, p)                                     # atomic; FileExistsError if the entry already exists
        created = True
    except FileExistsError:
        created = False
    finally:
        tmp.unlink()
    if not created:
        e = ledger_read(operation, record_sha, d)
        if e["state"] != "RUNNING":
            raise K.FittingNotApproved(f"approval for '{operation}' already consumed (state {e['state']}: {e.get('reason', '')})")
        diff = {k: (e.get(k), v) for k, v in binding.items() if e.get(k) != v}
        if diff:
            raise K.FittingNotApproved(f"approval for '{operation}' is bound to a different execution: {diff}")
        e["history"].append({"utc": _utc(), "event": "resumed after interruption", "pid": os.getpid()})
        _atomic_write(p, e)
        return e, "resumed"
    return entry, "created"


def ledger_set_state(operation, record_sha, state, reason, ledger_dir=None):
    """RUNNING -> STOPPED | COMPLETED (never back)."""
    if state not in ("STOPPED", "COMPLETED"):
        raise ValueError(state)
    p = ledger_path(operation, record_sha, ledger_dir)
    e = ledger_read(operation, record_sha, ledger_dir)
    if e is None or e["state"] != "RUNNING":
        raise K.FittingNotApproved(f"ledger transition to {state} refused (entry {None if e is None else e['state']})")
    e.update({"state": state, "reason": reason, "closed_utc": _utc()})
    e["history"].append({"utc": _utc(), "event": state, "reason": reason, "pid": os.getpid()})
    _atomic_write(p, e)
    return e


# ------------------------------------------------------------------------------------------------ orchestrator lock (C2, C3)
def lock_path(operation, ledger_dir=None):
    return Path(ledger_dir or LEDGER_DIR) / f"{operation}.lock"


def _try_lock(fd):
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd):
    if sys.platform == "win32":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


class OrchestratorLock:
    """OS byte-range lock held for the orchestrator's lifetime; the OS releases it when the process ends."""

    def __init__(self, operation, ledger_dir=None):
        self.path, self.fd = lock_path(operation, ledger_dir), None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _try_lock(fd)
        except OSError:
            os.close(fd)
            raise K.FittingNotApproved(f"another orchestrator holds {self.path.name}: concurrent execution refused")
        self.fd = fd
        return self

    def release(self):
        if self.fd is not None:
            try:
                _unlock(self.fd)
            finally:
                os.close(self.fd); self.fd = None


def lock_held_elsewhere(operation, ledger_dir=None):
    """True only if another process (or handle) currently holds the orchestrator lock."""
    p = lock_path(operation, ledger_dir)
    if not p.is_file():
        return False
    fd = os.open(p, os.O_RDONLY)
    try:
        try:
            _try_lock(fd)
        except OSError:
            return True
        _unlock(fd)
        return False
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------------------ F3 child file-access audit (C6)
def _norm(p):
    return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(p)))).replace("\\", "/")


def _under(p, root):
    r = root.rstrip("/")
    return p == r or p.startswith(r + "/")


DENY_PATTERNS = ["aawf_fusion_p1(1)", "frozen_test_split", "/features/c/", "/features/x/", "/features/e/", "/features_op/c/",
                 "/features_op/x/", "/features_op/e/", "/data/f3_runs/integration_check", "/data/f3_runs/env_probe", "/data/f3_dryrun"]


def f3_read_roots(out):
    """Allow-list for reads in an F3 child (C6). Directories admit everything below them, files only themselves."""
    from aawf_f3 import f3run as F3
    dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.__file__), str(Path(__file__).resolve().parents[1]),   # PKG_DIR
            str(out), str(LEDGER_DIR), str(F3.T2_DIR), str(K.F1_DIR), str(K.F2_DIR)}
    files = {str(K.F2_PACKAGE), str(K.RUN3_GPU_TAR), str(K.F1_REVIEW_RECORD), str(K.F2_REVIEW_RECORD), os.devnull,
             str(K.ROOT / F3.DESIGN_V5_PATH), str(K.ROOT / F3.AMENDMENT_A1_PATH), str(K.ROOT / F3.P2_RECORD_PATH)}
    return sorted(_norm(x) for x in dirs), sorted(_norm(x) for x in files)


def classify_read(path, roots):
    dirs, files = roots
    p = _norm(path); pl = p.lower()
    for pat in DENY_PATTERNS:
        if pat in pl:
            return False, f"restricted pattern {pat}"
    for inc in (K.F1_DIR, K.F2_DIR):                         # S scope only inside the incoming folders (= inputs.s_scope)
        r = _norm(inc)
        if _under(p, r):
            rel = pl[len(r):].lstrip("/")
            parts = rel.split("/")
            if any(x in ("c", "x", "e") for x in parts) or parts[-1].startswith(("c_", "x_", "e_")):
                return False, "protected set (C/X/E) refused before the freeze"
    if p in files:
        return True, "file"
    for r in dirs:
        if _under(p, r):
            return True, r
    return False, "outside allow-list"


def classify_write(path, write_root):
    p, r = _norm(path), _norm(write_root)
    for pat in DENY_PATTERNS:
        if pat in p.lower():
            return False, f"restricted pattern {pat}"
    if _under(p, r):
        return True, r
    if p == _norm(os.devnull):
        return True, "null device"
    return False, "write outside the F3 output folder"


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
WRITE_EVENTS = {"os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.truncate": (0,), "os.chmod": (0,),
                "os.chown": (0,), "os.utime": (0,), "os.symlink": (0, 1), "os.link": (0, 1), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
                "shutil.copytree": (1,), "shutil.move": (0, 1), "os.chflags": (0,), "os.lchmod": (0,), "os.lchown": (0,)}


def _is_write_open(args):
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else None
    if isinstance(mode, str) and any(c in mode for c in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


class F3Audit:
    """Installed once, at the very start of an F3 child process (before the approval check and before any numerical import).
    Hooks cannot be removed; never installed in the test process itself (subprocess tests only)."""

    def __init__(self, out, record_path, stage):
        self.out, self.record_path, self.stage = str(out), str(record_path), stage
        self.roots = f3_read_roots(out)
        self.n_opens, self.denied, self.terminating = 0, [], False

    def _terminate(self, rec):
        self.terminating = True
        self.denied.append(rec)
        try:
            os.makedirs(os.path.dirname(self.record_path), exist_ok=True)
            with open(self.record_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"stage": self.stage, "status": "INVALID", "terminated_by_audit": True, "denied": rec,
                                    "n_allowed_opens_before": self.n_opens, "exit_code": TERMINATE_EXIT_CODE}, indent=1))
        except Exception:  # noqa: BLE001  (termination must happen even if the evidence cannot be written)
            pass
        os._exit(TERMINATE_EXIT_CODE)

    def install(self):
        def hook(event, args):
            if self.terminating:
                return
            if event == "open":
                if not args or isinstance(args[0], int) or args[0] is None:
                    return
                if _is_write_open(args):
                    ok, why = classify_write(args[0], self.out); kind = "write"
                else:
                    ok, why = classify_read(args[0], self.roots); kind = "read"
                if ok:
                    self.n_opens += 1
                else:
                    self._terminate({"event": event, "kind": kind, "path": _norm(args[0]), "reason": why, "stage": self.stage})
            elif event in WRITE_EVENTS:
                for i in WRITE_EVENTS[event]:
                    if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)):
                        ok, why = classify_write(args[i], self.out)
                        if not ok:
                            self._terminate({"event": event, "kind": "write", "path": _norm(args[i]), "reason": why, "stage": self.stage})
        sys.addaudithook(hook)
        return self

    def summary(self):
        return {"n_allowed_opens": self.n_opens, "denied": self.denied}
