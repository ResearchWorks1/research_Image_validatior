"""Stage-level success/failure records and the final completion check (run 3, Task 3).

Why: in run 2 stage K stopped before writing its five outputs, stage L still ran, and the run looked
complete. Nothing recorded the failure. This module makes that impossible:

  * `Guard.stage(name)` wraps every notebook stage. On exit it writes reports/stage_status.json with
    ok / error (+ traceback) / interrupted, checks the stage's REQUIRED outputs (exist and parse), and syncs
    the work state to the store EVEN WHEN THE STAGE FAILED, so the failure evidence is backed up.
  * `Guard.require(*stages)` raises before a later stage runs if an earlier one is not ok (stage L refuses to
    archive an incomplete run).
  * `completion_check()` re-downloads the stored work_state tar, verifies its checksum and that every
    required file is INSIDE the stored copy, verifies dataset archive manifests, and only then writes
    reports/run_complete.json. The importer and validator require that file.
Inputs: work dir, a remote sink, WorkSync. Outputs: stage_status.json, run_complete.json.
"""
from __future__ import annotations
import contextlib
import json
import os
import tarfile
import tempfile
import time
import traceback

from . import progress


def _parses(path):
    try:
        if path.endswith(".json"):
            with open(path, encoding="utf-8") as f:
                json.load(f)
        elif path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        json.loads(line)
        return True
    except (OSError, ValueError):
        return False


class StageFailed(RuntimeError):
    pass


class Guard:
    sync_on_start = False

    def __init__(self, work, sync=None, required=None, fail_injection=None, sync_on_start=False):
        """required: {stage: [paths relative to work]}. fail_injection: a stage name that raises on purpose
        (laptop dry runs only; the notebooks keep it None)."""
        self.work, self.sync = work, sync
        self.required = required or {}
        self.fail_injection = fail_injection
        self.sync_on_start = sync_on_start
        self.path = os.path.join(work, "reports", "stage_status.json")
        self.status = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.status = json.load(f)
        # A stage still 'running' in a restored state means the previous session died inside it (kernel killed,
        # e.g. out of RAM, or a runtime reset): no exception handler ran. Record that explicitly.
        for name, rec in self.status.items():
            if rec.get("status") == "running":
                rec["status"] = "crashed_previous_session"
                rec["error"] = ("the session ended while this stage was running (kernel killed, e.g. out of RAM, or a "
                                "runtime reset); no Python exception was raised")
        self._write() if self.status else None

    def crashed(self, name):
        return (self.status.get(name) or {}).get("status") == "crashed_previous_session" or any(
            a.get("status") == "crashed_previous_session" for a in (self.status.get(name) or {}).get("attempts", []))

    def _write(self):
        progress.atomic_write_json(self.path, self.status)

    def missing(self, stage):
        return [p for p in self.required.get(stage, []) if not (os.path.exists(os.path.join(self.work, p))
                                                                and _parses(os.path.join(self.work, p)))]

    @contextlib.contextmanager
    def stage(self, name):
        prev = self.status.get(name)
        attempts = (prev.get("attempts", []) + [{k: prev.get(k) for k in ("status", "error", "started", "finished")}]) if prev else []
        rec = {"stage": name, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running", "attempts": attempts}
        self.status[name] = rec; self._write()
        if self.sync is not None and self.sync_on_start:      # so a killed kernel leaves 'running' in the STORED state
            try:
                self.sync.now(f"{name}:start")
            except Exception:
                pass
        t0 = time.time()
        try:
            if self.fail_injection == name:
                raise StageFailed(f"injected failure in {name} (dry-run test)")
            yield rec
            miss = self.missing(name)
            if miss:
                raise StageFailed(f"stage {name} finished but required outputs are missing or unreadable: {miss}")
            rec["status"] = "ok"
        except BaseException as e:                      # includes KeyboardInterrupt: recorded as interrupted
            rec["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-6000:]
            raise
        finally:
            rec["seconds"] = round(time.time() - t0, 1)
            rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.status[name] = rec; self._write()
            if self.sync is not None:
                try:
                    self.sync.now(f"{name}:{rec['status']}")
                except Exception as se:                  # a failed sync must not hide the original error
                    rec["sync_error"] = f"{type(se).__name__}: {se}"; self._write()

    def require(self, *stages):
        bad = {s: (self.status.get(s) or {}).get("status", "not run") for s in stages
               if (self.status.get(s) or {}).get("status") != "ok" or self.missing(s)}
        if bad:
            raise StageFailed(f"refusing to continue: earlier stages not complete: {bad}. "
                              "See reports/stage_status.json; re-run the failed stage first.")
        return True

    def completion_check(self, sink, state_name, archives=(), all_required=True, extra_problems=()):
        """Download the stored state tar, verify every required file is inside it; verify archive manifests.
        `extra_problems`: notebook-level conditions that also make the run incomplete (e.g. a recovery still pending).
        Writes reports/run_complete.json or run_incomplete.json and removes the other one (a stale 'complete' record
        from an earlier session must never survive an incomplete re-run), then syncs so the record itself is stored."""
        from . import remote
        req = sorted({p for ps in self.required.values() for p in ps}) if all_required else []
        problems = list(extra_problems)
        not_ok = {s: r.get("status") for s, r in self.status.items() if r.get("status") != "ok"}
        if not_ok:
            problems.append(f"stages not ok: {not_ok}")
        with tempfile.TemporaryDirectory() as td:
            local = os.path.join(td, "state.tar")
            if not sink.get(state_name, local):
                problems.append(f"stored state {state_name} not found")
                members = set()
            else:
                rem = sink.checksum(state_name)
                algo, rv = (rem or (None, None)) if isinstance(rem, tuple) else (None, rem)
                with tarfile.open(local) as t:
                    members = {m.name for m in t if m.isfile()}
                if rv is not None and algo is not None:
                    lv = remote.local_digest(local, algo)
                    if lv != rv:
                        problems.append(f"downloaded state checksum {lv} != store {rv}")
        missing_in_store = [p for p in req if p not in members]
        if missing_in_store:
            problems.append(f"required files missing from the STORED state: {missing_in_store}")
        arch = {}
        for a in archives:
            ok = sink.exists(f"{a}.tar") and sink.exists(f"{a}.manifest.json")
            arch[a] = "present" if ok else "MISSING"
            if not ok:
                problems.append(f"archive {a} missing in store")
        rec = {"checked": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state_name, "required_files": len(req),
               "stored_members": len(members), "missing_in_store": missing_in_store, "archives": arch,
               "stage_status": {s: r.get("status") for s, r in self.status.items()},
               "complete": not problems, "problems": problems}
        name, other = ("run_complete.json", "run_incomplete.json") if not problems else ("run_incomplete.json", "run_complete.json")
        progress.atomic_write_json(os.path.join(self.work, "reports", name), rec)
        if os.path.exists(os.path.join(self.work, "reports", other)):
            os.remove(os.path.join(self.work, "reports", other))
        if self.sync is not None:
            self.sync.now("completion_check")
        return rec
