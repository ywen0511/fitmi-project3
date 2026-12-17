"""Select immutable recovery generations and retire only superseded project snapshots."""
import json
import shutil
import sys

from publish import ROOT, guard, release, sha
from restore import restore
sys.path.insert(0, str(ROOT))
from p3.recovery import verify, sync_dir


def select(point):
    """Capture one pre-upload inventory. Never delete files created after this scan."""
    keep, retire = [], []
    latest_best = None
    generations = point.generations()
    for path in generations:
        try:
            meta = verify(path, point.key, point.commit)
        except (ValueError, OSError):
            print("Leaving damaged generation untouched", path.name, file=sys.stderr)
            continue
        if meta.get("is_best") is True and latest_best is None:
            latest_best = path
        if len(keep) < 2 or path == latest_best:
            keep.append(path)
        elif meta.get("rotation_version") == 1 and type(meta.get("is_best")) is bool:
            retire.append((path, sha(path / "snapshot.json")))
    if generations and not keep:
        raise ValueError("No valid generation")
    return keep, latest_best, retire


def download(tag, dest):
    guard()
    release("download", tag, "--dir", str(dest))
    guard()


def check_remote(tag, tmp, expected_manifest, payload, points):
    """Round-trip actual GitHub assets, comparing against the local packed manifest."""
    parts = tmp / "download"
    parts.mkdir()
    download(tag, parts)
    dest = tmp / "restored"
    restore(parts, dest, expected_manifest=expected_manifest)
    if json.loads((dest / "status.json").read_text()) != payload:
        raise ValueError("Restored recovery status differs")
    for key, (point, keep, _, _) in points.items():
        for path in keep:
            restored = dest / "points" / key / path.name
            verify(restored, key, point.commit)
            if sha(restored / "snapshot.json") != sha(path / "snapshot.json"):
                raise ValueError("Restored checkpoint differs from the selected generation")


def rotate(points):
    """Called only after a successful verified download. Never follow links or prune unknowns."""
    count = 0
    for key, (point, keep, best, retire) in points.items():
        if len(keep) < 2 or not retire:
            continue
        if (point.path.is_symlink() or point.path.parent.is_symlink() or
                point.path.parent.parent.is_symlink() or point.path.name != key):
            raise ValueError("Unsafe recovery store")
        if best is not None and best not in keep:
            raise ValueError("Best generation must be retained")
        for path in keep:
            verify(path, key, point.commit)
        for path, expected in retire:
            if path.parent != point.path or path in keep or path.name >= keep[1].name:
                raise ValueError("Refusing to retire an unrecognized path")
            try:
                verify(path, key, point.commit)
                if sha(path / "snapshot.json") != expected:
                    continue
            except (ValueError, OSError):
                continue
            shutil.rmtree(path)
            count += 1
        sync_dir(point.path)
    return count
