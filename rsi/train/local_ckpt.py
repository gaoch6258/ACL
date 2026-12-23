"""Single GPU. Local durable save and bounded background publish to the run store."""
import hashlib
import os
from pathlib import Path
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

BLOCK = 4 << 20


def sync_dir(d):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(dst, writer):
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, dst)
            sync_dir(dst.parent)
        finally:
            tmp.unlink(missing_ok=True)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def latest(d):
    marker = d / "LATEST"
    if not marker.exists():
        return ""
    name = marker.read_text().strip()
    if not re.fullmatch(r"round-[0-9]{6}\.pt", name) or not (d / name).is_file():
        raise IOError(f"bad pointer {marker}")
    return name


class LocalMirror:
    def __init__(self, out, cache, keep):
        self.remote = Path(out) / "ckpt"
        self.remote.mkdir(parents=True, exist_ok=True)
        rid = self.remote / "RUN_ID"
        # The launcher holds the run lock. Re-created runs get a new namespace.
        if not rid.exists():
            atomic(rid, lambda f: f.write(uuid4().hex.encode()))
        key = rid.read_text().strip()
        if not re.fullmatch("[0-9a-f]{32}",key):
            raise ValueError("invalid checkpoint namespace")
        self.local = Path(cache) / key
        self.local.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.keep = max(2, keep)
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="ckpt")
        self.job = None
        # A killed process can leave a fully committed local round ahead of the mirror.
        here, there = latest(self.local), latest(self.remote)
        if here > there:
            if sha(self.local / here) != (self.local / (here+".sha256")).read_text():
                raise IOError("local snapshot checksum mismatch")
            self.publish(here)
        elif here and here == there:
            if sha(self.local / here) != (self.local / (here+".sha256")).read_text():
                raise IOError("local snapshot checksum mismatch")

    def resume_path(self):
        name = latest(self.remote)
        if not name:
            return None
        if latest(self.local) == name:
            return self.local / name
        src = self.remote / name
        sidecar = self.remote / (name+".sha256")
        if sidecar.exists() and sha(src) != sidecar.read_text():
            raise IOError("durable snapshot checksum mismatch")
        return src

    def save(self, name, state):
        import torch
        self.flush()
        if name < latest(self.local):
            raise ValueError("checkpoint regression")
        dst = self.local / name
        atomic(dst, lambda f: torch.save(state, f))
        digest = sha(dst)
        atomic(self.local / (name+".sha256"), lambda f: f.write(digest.encode()))
        atomic(self.local / "LATEST", lambda f: f.write(name.encode()))
        self.job = self.pool.submit(self.publish,name)

    def publish(self,name):
        if latest(self.remote)>name:
            raise ValueError("refusing to roll back durable checkpoint")
        src = self.local / name
        digest = (self.local / (name+".sha256")).read_text()
        def copy(f):
            h = hashlib.sha256()
            with src.open("rb") as r:
                for block in iter(lambda:r.read(BLOCK),b""):
                    h.update(block)
                    f.write(block)
            f.flush()
            os.fsync(f.fileno())
            if h.hexdigest()!=digest or sha(Path(f.name))!=digest:
                raise IOError("checkpoint copy mismatch")
        atomic(self.remote / name,copy)
        atomic(self.remote / (name+".sha256"),lambda f:f.write(digest.encode()))
        atomic(self.remote / "LATEST",lambda f:f.write(name.encode()))
        for d in (self.remote,self.local):
            versions=sorted(p for p in d.glob("round-*.pt") if re.fullmatch(r"round-\d{6}\.pt",p.name) and p.name<=name)
            for p in versions[:-self.keep]:
                p.unlink(missing_ok=True)
                (d/(p.name+".sha256")).unlink(missing_ok=True)
        print("RSI_MIRRORED",name,digest,flush=True)

    def flush(self):
        if self.job:
            self.job.result()
            self.job=None

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
