"""Import a Phase 2 Colab run (downloaded from the persistent store) into the project, read-only.

    .venv\Scripts\python.exe tools\import_phase2_run.py <download> [<download> ...] [--run-id run2_clean]

<download>: what you downloaded from Google Drive: the run folder itself, a parent folder that contains it,
the zip(s) Google Drive makes when you download a folder, or the individual files (work_state.tar,
*.manifest.json, *.tar). Several inputs are merged.

Result: data/colab_runs/phase2_<run_id>/
    store/<run_id>/...          exact copies of the downloaded store files
    work/                       work_state.tar unpacked (reports/, manifests/, reviews/, progress.jsonl)
    import_record.json          sha256 of every imported file, archive verification results

Safety: nothing outside data/colab_runs/phase2_<run_id>/ is written; existing files are never overwritten
(a second import only adds files that are missing); tar/zip members are checked against path traversal.
Dataset archives are verified against their manifests (tar sha256 and every member's sha256), streamed, so
memory use stays small.
"""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha256_file(p, block=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def _safe(base, rel):
    out = os.path.abspath(os.path.join(base, rel))
    if not out.startswith(os.path.abspath(base) + os.sep):
        raise ValueError(f"unsafe path in archive: {rel}")
    return out


def _collect(inputs, run_id, tmp):
    """Return {path relative to the run folder: source file}. Zips are unpacked into tmp first."""
    found = {}

    def add_tree(d):
        d = pathlib.Path(d)
        runs = [p for p in d.rglob(run_id) if p.is_dir()] if d.name != run_id else [d]
        if runs:
            for r in runs:
                for f in r.rglob("*"):
                    if f.is_file():
                        found.setdefault(f.relative_to(r).as_posix(), f)
        else:                                 # loose files: place by name
            for f in d.rglob("*"):
                if f.is_file():
                    add_file(f)

    def add_file(f):
        f = pathlib.Path(f)
        if f.suffix == ".zip":
            dst = pathlib.Path(tempfile.mkdtemp(dir=tmp))
            with zipfile.ZipFile(f) as z:
                for m in z.infolist():
                    if not m.is_dir():
                        out = _safe(dst, m.filename)
                        os.makedirs(os.path.dirname(out), exist_ok=True)
                        with z.open(m) as s, open(out, "wb") as o:
                            shutil.copyfileobj(s, o, 1 << 20)
            add_tree(dst)
        elif f.name.startswith("work_state") or f.name == ".store_probe.txt":
            found.setdefault(f.name, f)
        elif f.name.endswith(".tar") or f.name.endswith(".manifest.json"):
            found.setdefault(f"datasets/{f.name}", f)

    for i in inputs:
        p = pathlib.Path(i)
        if not p.exists():
            raise SystemExit(f"not found: {p}")
        add_tree(p) if p.is_dir() else add_file(p)
    return found


def verify_archive(tar_p, man_p):
    man = json.load(open(man_p))
    res = {"name": man.get("name"), "manifest_files": man.get("n_files"), "tar_sha256_expected": man.get("tar_sha256")}
    if not os.path.exists(tar_p):
        return {**res, "status": "tar_not_downloaded"}
    res["tar_sha256_actual"] = sha256_file(tar_p)
    res["tar_sha256_ok"] = res["tar_sha256_actual"] == man.get("tar_sha256")
    want = man.get("files", {})
    seen, bad = set(), []
    with tarfile.open(tar_p) as t:
        for m in t:
            if not m.isfile():
                continue
            seen.add(m.name)
            h = hashlib.sha256()
            f = t.extractfile(m)
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
            if m.name not in want or want[m.name]["sha256"] != h.hexdigest():
                bad.append(m.name)
    res.update({"members": len(seen), "members_bad_or_unexpected": bad[:20], "n_bad": len(bad),
                "missing_from_tar": sorted(set(want) - seen)[:20], "n_missing": len(set(want) - seen)})
    res["status"] = "verified" if res["tar_sha256_ok"] and not bad and not res["n_missing"] else "FAILED"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--run-id", default="run2_clean")
    ap.add_argument("--dest", default=None, help="default: data/colab_runs/phase2_<run_id> (tests use a scratch folder)")
    a = ap.parse_args()
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "data" / "colab_runs" / f"phase2_{a.run_id}"
    dest.mkdir(parents=True, exist_ok=True)
    store, work = dest / "store" / a.run_id, dest / "work"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        found = _collect(a.inputs, a.run_id, tmp)
        if "work_state.tar" not in found:
            raise SystemExit("work_state.tar not found in the inputs: download MyDrive/AAWF/phase2_store/"
                             f"{a.run_id}/work_state.tar (see docs/PHASE2_RUN2_IMPORT.md)")
        copied, kept = [], []
        for rel, src in sorted(found.items()):
            out = pathlib.Path(_safe(store, rel))
            if out.exists():
                kept.append(rel)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
            copied.append(rel)
    work.mkdir(parents=True, exist_ok=True)
    unpacked, skipped = 0, 0
    with tarfile.open(store / "work_state.tar") as t:
        for m in t:
            if not m.isfile():
                continue
            out = _safe(work, m.name)
            if os.path.exists(out):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with t.extractfile(m) as s, open(out, "wb") as o:
                shutil.copyfileobj(s, o, 1 << 20)
            unpacked += 1
    files = {p.relative_to(store).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in sorted(store.rglob("*")) if p.is_file()}
    archives = {}
    for man in sorted((store / "datasets").glob("*.manifest.json")) if (store / "datasets").exists() else []:
        name = man.name[:-len(".manifest.json")]
        print(f"verifying archive {name} ...", flush=True)
        archives[name] = verify_archive(store / "datasets" / f"{name}.tar", man)
    rec = {"imported": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": a.run_id, "inputs": [str(i) for i in a.inputs],
           "copied": copied, "already_present_not_overwritten": kept, "work_state_members_unpacked": unpacked,
           "work_state_members_already_present": skipped, "files": files, "archives": archives}
    rp = dest / "import_record.json"
    if rp.exists():
        rp = dest / f"import_record.{time.strftime('%Y%m%d-%H%M%S')}.json"
    rp.write_text(json.dumps(rec, indent=1))
    print(f"imported into {dest}")
    print(f"  store files: {len(files)} ({len(copied)} new, {len(kept)} already present)")
    print(f"  work_state.tar: {unpacked} files unpacked into {work}")
    for n, r in archives.items():
        print(f"  archive {n:24s} {r['status']}" + (f"  ({r.get('members')} files)" if 'members' in r else ""))
    print(f"  record: {rp}")
    print("next: .venv\\Scripts\\python.exe tools\\validate_phase2_run2.py")
    return 0 if all(r["status"] in ("verified", "tar_not_downloaded") for r in archives.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
