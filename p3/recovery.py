"""Worker-side, immutable restart points on the restricted shared filesystem."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "runs" / "recovery-store"
STATES = {"state.pt", "state.npz", "state.json", "state.safetensors"}
ALLOWED = STATES | {"metrics.json", "results.jsonl", "results.parquet", "results.npz",
                    "adapter.safetensors", "cursor.json", "rng.npz"}


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity(job, commit):
    payload = json.dumps([commit, job], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def verify(path, key, commit):
    if path.is_symlink() or not path.is_dir() or not re.fullmatch(r'g[0-9]{16}', path.name):
        raise ValueError("Invalid generation")
    files = list(path.iterdir())
    if any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in files):
        raise ValueError("Unsafe checkpoint member")
    meta = json.loads((path / "snapshot.json").read_text())
    if not isinstance(meta, dict) or (meta.get("key"), meta.get("commit"), meta.get("generation")) != (key, commit, path.name):
        raise ValueError("Wrong run or revision")
    hashes = meta.get("files")
    names = {p.name for p in files} - {"snapshot.json"}
    if (not isinstance(hashes, dict) or set(hashes) != names or not names <= ALLOWED
            or not names & STATES or "metrics.json" not in names):
        raise ValueError("Incomplete restart point")
    for name in names:
        member = path / name
        if not member.stat().st_size or digest(member) != hashes[name]:
            raise ValueError("Corrupt restart point")
    metrics = json.loads((path / "metrics.json").read_text())
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Missing partial metrics")
    return meta


class Recovery:
    """One writer per immutable job. Save at safe boundaries at least every 30 minutes."""
    def __init__(self, job, *, store=STORE, commit=None):
        self.commit = commit or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.key = identity(job, self.commit)
        self.path = Path(store) / self.key
        self.last = None

    def stopping(self):
        return bool(os.getenv("P3_WORK")) and (Path(os.environ["P3_WORK"]) / "STOP").exists()

    def due(self):
        return self.stopping() or self.last is None or time.monotonic() - self.last >= 1800

    def generations(self):
        return sorted((p for p in self.path.glob("g*") if re.fullmatch(r"g[0-9]{16}", p.name)),
                      reverse=True)

    def latest(self):
        candidates = self.generations()
        for path in candidates:
            try:
                verify(path, self.key, self.commit)
                return path
            except (OSError, ValueError):
                print("Ignoring damaged restart generation", path.name, flush=True)
        if candidates:
            raise ValueError("No valid local checkpoint. Restore the last verified release.")
        return None

    def save(self, metrics, writer, *, is_best=False):
        """writer(tmp_dir) writes a compact, self-contained restart state and cumulative results."""
        if not isinstance(is_best, bool):
            raise TypeError("is_best must be a validation-based Boolean")
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        previous = self.generations()
        n = int(previous[0].name[1:]) + 1 if previous else 1
        dest = self.path / f"g{n:016d}"
        tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=self.path))
        try:
            (tmp / "metrics.json").write_text(json.dumps(metrics, sort_keys=True, allow_nan=False))
            writer(tmp)
            hashes = {}
            for file in tmp.iterdir():
                if file.name not in ALLOWED or file.is_symlink() or not file.is_file() or file.stat().st_nlink != 1:
                    raise ValueError("Unexpected recovery file")
                hashes[file.name] = digest(file)
            meta = dict(key=self.key, commit=self.commit, generation=dest.name, files=hashes,
                        saved_unix=time.time(), is_best=is_best, rotation_version=1)
            (tmp / "snapshot.json").write_text(json.dumps(meta, sort_keys=True, allow_nan=False))
            for file in tmp.iterdir():
                with file.open("rb") as stream:
                    os.fsync(stream.fileno())
            sync_dir(tmp)
            if not set(hashes) & STATES or not isinstance(metrics, dict) or not metrics or any(
                    not f.stat().st_size for f in tmp.iterdir()):
                raise ValueError("Need nonempty state and metrics")
            tmp.rename(dest)
            sync_dir(self.path)
            verify(dest, self.key, self.commit)
            self.last = time.monotonic()
            return dest
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
