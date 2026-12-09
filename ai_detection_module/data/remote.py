"""Persistent stores ("sinks") for Colab runs, chosen because Drive mounting can fail
("credential propagation was unsuccessful").

All sinks have the same small interface: put(local_file, name), get(name, local_file) -> bool,
exists(name), list(prefix), checksum(name) -> (algo, hex) or None. `name` is a relative path such as
"run2_clean/work_state.tar". Nothing is ever deleted by these classes.

  LocalSink      any directory: a mounted Google Drive (/content/drive/MyDrive/...) or a laptop folder
  DriveAPISink   Google Drive through the Drive REST API after google.colab.auth.authenticate_user()
                 (a different sign-in path from drive.mount; often works when mounting does not)
  HFSink         a PRIVATE Hugging Face dataset repo, token from Colab Secrets (HF_TOKEN); no Google sign-in
  DownloadSink   last resort: collects files under /content/aawf_export for a browser download;
                 restore = upload that zip back into /content and use LocalSink on the extracted folder

`WorkSync` keeps the small run state (progress, parts, reports, manifests) in one tar per run, uploaded
at most every `min_interval` seconds and at the end of every stage; the previous copy is kept as *.prev.tar.
"""
from __future__ import annotations
import hashlib
import io
import os
import shutil
import tarfile
import time


def _sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


class LocalSink:
    kind = "local directory"

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _p(self, name):
        p = os.path.abspath(os.path.join(self.root, name))
        if not p.startswith(os.path.abspath(self.root) + os.sep):
            raise ValueError(f"unsafe name {name}")
        return p

    def put(self, local, name):
        d = self._p(name)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(local, d + ".tmp")
        os.replace(d + ".tmp", d)

    def get(self, name, local):
        s = self._p(name)
        if not os.path.exists(s):
            return False
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        shutil.copyfile(s, local + ".tmp")
        os.replace(local + ".tmp", local)
        return True

    def exists(self, name):
        return os.path.exists(self._p(name))

    def list(self, prefix=""):
        base = self._p(prefix) if prefix else os.path.abspath(self.root)
        out = []
        for a, _, fs in os.walk(base if os.path.isdir(base) else os.path.dirname(base)):
            for f in fs:
                rel = os.path.relpath(os.path.join(a, f), self.root).replace(os.sep, "/")
                if rel.startswith(prefix) and not rel.endswith(".tmp"):
                    out.append(rel)
        return sorted(out)

    def checksum(self, name):
        p = self._p(name)
        return ("sha256", _sha256(p)) if os.path.exists(p) else None


class HFSink:
    """Private HF dataset repo. Create it once (the notebook does: private=True). Large files go through LFS,
    whose sha256 is used for verification. `api` can be injected for tests."""
    kind = "Hugging Face private dataset repo"

    def __init__(self, repo_id, token=None, api=None, create=True):
        from huggingface_hub import HfApi
        self.repo_id, self.token = repo_id, token
        self.api = api or HfApi(token=token)
        if create:
            self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
            info = self.api.repo_info(repo_id, repo_type="dataset")
            if not getattr(info, "private", False):
                raise RuntimeError(f"{repo_id} is PUBLIC. Use a private repo: OpenSDI images are research-use only.")

    def put(self, local, name):
        self.api.upload_file(path_or_fileobj=local, path_in_repo=name, repo_id=self.repo_id, repo_type="dataset",
                             commit_message=f"aawf backup {name}")

    def get(self, name, local):
        if not self.exists(name):
            return False
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(self.repo_id, name, repo_type="dataset", token=self.token)
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        shutil.copyfile(p, local + ".tmp")
        os.replace(local + ".tmp", local)
        return True

    def list(self, prefix=""):
        return sorted(f for f in self.api.list_repo_files(self.repo_id, repo_type="dataset") if f.startswith(prefix))

    def exists(self, name):
        return name in self.list(os.path.dirname(name))

    def checksum(self, name):
        infos = self.api.get_paths_info(self.repo_id, [name], repo_type="dataset")
        for i in infos:
            lfs = getattr(i, "lfs", None)
            if lfs is not None:
                return ("sha256", getattr(lfs, "sha256", None) or lfs["sha256"])
            return ("git-blob-sha1", getattr(i, "blob_id", None))
        return None


class DriveAPISink:
    """Google Drive via the REST API (folder MyDrive/<root>). Needs google.colab.auth.authenticate_user() first.
    Drive reports md5Checksum, which is used for verification. Re-uploading a name adds a new revision."""
    kind = "Google Drive (REST API)"

    def __init__(self, root="AAWF_backups", service=None):
        if service is None:
            from googleapiclient.discovery import build
            service = build("drive", "v3", cache_discovery=False)
        self.svc, self._ids = service, {}
        self.root_id = self._folder(root, "root")

    def _q(self, q):
        return self.svc.files().list(q=q, fields="files(id,name,md5Checksum,size)", spaces="drive", pageSize=1000).execute()["files"]

    def _folder(self, name, parent):
        key = (parent, name)
        if key not in self._ids:
            safe = name.replace("'", "\\'")
            f = self._q(f"name='{safe}' and '{parent}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false")
            self._ids[key] = f[0]["id"] if f else self.svc.files().create(
                body={"name": name, "parents": [parent], "mimeType": "application/vnd.google-apps.folder"}, fields="id").execute()["id"]
        return self._ids[key]

    def _parent(self, name, create=True):
        pid = self.root_id
        for part in name.split("/")[:-1]:
            pid = self._folder(part, pid) if create else self._ids.get((pid, part)) or self._folder(part, pid)
        return pid

    def _file(self, name):
        pid = self._parent(name)
        safe = name.split("/")[-1].replace("'", "\\'")
        f = self._q(f"name='{safe}' and '{pid}' in parents and trashed=false")
        return pid, (f[0] if f else None)

    def put(self, local, name):
        from googleapiclient.http import MediaFileUpload
        pid, f = self._file(name)
        media = MediaFileUpload(local, resumable=True, chunksize=64 << 20)
        req = (self.svc.files().update(fileId=f["id"], media_body=media) if f else
               self.svc.files().create(body={"name": name.split("/")[-1], "parents": [pid]}, media_body=media, fields="id"))
        resp = None
        while resp is None:
            _, resp = req.next_chunk()

    def get(self, name, local):
        from googleapiclient.http import MediaIoBaseDownload
        _, f = self._file(name)
        if not f:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        with open(local + ".tmp", "wb") as fh:
            dl = MediaIoBaseDownload(fh, self.svc.files().get_media(fileId=f["id"]), chunksize=64 << 20)
            done = False
            while not done:
                _, done = dl.next_chunk()
        os.replace(local + ".tmp", local)
        return True

    def exists(self, name):
        return self._file(name)[1] is not None

    def list(self, prefix=""):
        out = []

        def walk(fid, path):
            for f in self.svc.files().list(q=f"'{fid}' in parents and trashed=false",
                                           fields="files(id,name,mimeType)", pageSize=1000).execute()["files"]:
                p = f"{path}{f['name']}"
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    walk(f["id"], p + "/")
                else:
                    out.append(p)
        walk(self.root_id, "")
        return sorted(p for p in out if p.startswith(prefix))

    def checksum(self, name):
        _, f = self._file(name)
        return ("md5", f.get("md5Checksum")) if f else None


class DownloadSink(LocalSink):
    kind = "browser download (NOT automatic: download the zip yourself)"

    def __init__(self, root="/content/aawf_export"):
        super().__init__(root)

    def download_zip(self, label="aawf_backup"):
        z = shutil.make_archive(f"/content/{label}_{time.strftime('%Y%m%d-%H%M%S')}", "zip", self.root)
        try:
            from google.colab import files
            files.download(z)
        except Exception as e:                      # outside Colab
            print("download manually:", z, e)
        return z


def local_digest(path, algo):
    if algo == "sha256":
        return _sha256(path)
    if algo == "md5":
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    if algo == "git-blob-sha1":                    # small non-LFS files on the Hugging Face Hub
        h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    return None


def put_verified(sink, local, name):
    """Upload and confirm the stored copy's checksum equals the local file's. Returns a record."""
    sink.put(local, name)
    cs = sink.checksum(name)
    if cs is None:
        raise IOError(f"{name}: not found in {sink.kind} after upload")
    algo, remote = cs
    loc = local_digest(local, algo)
    ok = loc is None or loc == remote
    if not ok:
        raise IOError(f"{name}: checksum mismatch after upload ({algo} local {loc} != remote {remote})")
    return {"name": name, "bytes": os.path.getsize(local), "algo": algo, "remote": remote, "verified": loc is not None}


class WorkSync:
    """Mirror a small work dir (progress, parts, reports, manifests, reviews) to a sink as one tar."""

    def __init__(self, sink, work_dir, run_id, min_interval=600, exclude=(".tmp",), state_name="work_state"):
        """state_name: run 3 uses 'work_state_gpu' and 'work_state_cpu' so two notebooks never overwrite
        each other's state in the same run folder."""
        self.sink, self.work, self.run_id = sink, work_dir, run_id
        self.min_interval, self.exclude = min_interval, exclude
        self.last = 0.0
        self.state_name = state_name
        self.name = f"{run_id}/{state_name}.tar"

    def _tar(self):
        tmp = os.path.join(os.path.dirname(os.path.abspath(self.work)), f".{self.run_id}_{self.state_name}.tar")
        with tarfile.open(tmp, "w") as t:
            for a, _, fs in os.walk(self.work):
                for f in sorted(fs):
                    if not f.endswith(self.exclude):
                        p = os.path.join(a, f)
                        t.add(p, arcname=os.path.relpath(p, self.work).replace(os.sep, "/"), recursive=False)
        return tmp

    def now(self, label=""):
        tmp = self._tar()
        if self.sink.exists(self.name):          # keep the previous state as well
            prev = tmp + ".prev"
            if self.sink.get(self.name, prev):
                self.sink.put(prev, f"{self.run_id}/{self.state_name}.prev.tar")
                os.remove(prev)
        rec = put_verified(self.sink, tmp, self.name)
        os.remove(tmp)
        self.last = time.time()
        print(f"[sync{(' ' + label) if label else ''}] work state -> {self.sink.kind}: {self.name} "
              f"({rec['bytes'] / 1e6:.1f} MB, {rec['algo']} verified={rec['verified']})")
        return rec

    def maybe(self, label=""):
        if time.time() - self.last >= self.min_interval:
            return self.now(label)
        return None

    def restore(self):
        """If the sink has a state for this run and the local work dir has no progress yet, extract it."""
        if os.path.exists(os.path.join(self.work, "progress.jsonl")):
            return "local work dir already has progress: kept"
        tmp = os.path.join(os.path.dirname(os.path.abspath(self.work)), f".{self.run_id}_{self.state_name}_restore.tar")
        if not self.sink.get(self.name, tmp):
            return "no saved state for this run id: starting fresh"
        base = os.path.abspath(self.work)
        os.makedirs(base, exist_ok=True)
        n = 0
        with tarfile.open(tmp) as t:
            for m in t:
                out = os.path.abspath(os.path.join(base, m.name))
                if not out.startswith(base + os.sep) or not m.isfile():
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with t.extractfile(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
        os.remove(tmp)
        return f"restored {n} files of run '{self.run_id}' from {self.sink.kind}"


def push_archive(sink, local_tar, local_manifest, run_id, name):
    """Upload a dataset archive + its manifest made by backup.archive_dir; checksum-verified."""
    recs = [put_verified(sink, local_tar, f"{run_id}/datasets/{name}.tar"),
            put_verified(sink, local_manifest, f"{run_id}/datasets/{name}.manifest.json")]
    return recs


def pull_archive(sink, run_id, name, local_dir):
    os.makedirs(local_dir, exist_ok=True)
    ok = sink.get(f"{run_id}/datasets/{name}.tar", os.path.join(local_dir, name + ".tar"))
    ok = ok and sink.get(f"{run_id}/datasets/{name}.manifest.json", os.path.join(local_dir, name + ".manifest.json"))
    return bool(ok)
