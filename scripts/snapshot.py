"""Coordinator only. Back up changed recovery points, even while the array is running."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from publish import ROOT, pack, publish, run
from rotation import select, check_remote, rotate
sys.path.insert(0, str(ROOT))
from p3.recovery import Recovery, STORE, digest, sync_dir, verify


def backup(folder, jobs, head, *, store=STORE, upload=False, flush=False, now=None):
    now = time.time() if now is None else now
    receipt = folder / "last-recovery.json"
    prior = json.loads(receipt.read_text()) if receipt.exists() else {}
    if not flush and prior and now - prior["verified_unix"] < 7200:
        return
    selected = {}
    damaged = []
    for job in jobs:
        point = Recovery(job, store=store, commit=head)
        try:
            keep, best, retire = select(point)
        except (ValueError, OSError):
            damaged.append(point.key)
            continue
        if keep:
            selected[point.key] = (point, keep, best, retire)
    if damaged:
        print("No valid generation for", len(damaged), "job(s). Restore from prior releases.", file=sys.stderr)
        if not selected:
            raise ValueError("No usable snapshot to publish")
    if not selected:
        return
    # Each release is self-contained so restoration never requires a chain of deltas.
    retained = {key: [[p.name, digest(p / "snapshot.json")] for p in keep]
                for key, (_, keep, _, _) in selected.items()}
    index = {key: values[0] for key, values in retained.items()}
    best = {key: p.name for key, (_, _, p, _) in selected.items() if p is not None}
    payload = dict(state="partial", purpose="recovery", stage=folder.name,
                   commit=head, generations=index, expected_jobs=len(jobs), damaged=damaged,
                   retained=retained, best=best)
    data = json.dumps(payload, sort_keys=True)
    tag = "recovery-" + folder.name + "-" + hashlib.sha256(data.encode()).hexdigest()[:16]
    if prior.get("tag") == tag:
        return
    with tempfile.TemporaryDirectory(dir=folder, prefix=".recovery-") as tmp:
        out = Path(tmp) / "export"
        out.mkdir()
        (out / "status.json").write_text(data)
        for key, (_, keep, _, _) in selected.items():
            for path, (_, expected) in zip(keep, retained[key]):
                dest = out / "points" / key / path.name
                shutil.copytree(path, dest, symlinks=True)
                verify(dest, key, head)
                if digest(dest / "snapshot.json") != expected:
                    raise ValueError("Snapshot changed during copy")
        parts = Path(tmp) / "parts"
        assets = pack(out, parts, tag, head)
        if upload:
            manifest_sha = digest(parts / "manifest.json")
            shutil.rmtree(out)  # Only the temporary staging copy.
            publish(tag, assets, head)
            shutil.rmtree(parts)
            check_remote(tag, Path(tmp), manifest_sha, payload, selected)
            removed = rotate(selected)
            tmp_receipt = Path(tmp) / "receipt.json"
            tmp_receipt.write_text(json.dumps(dict(tag=tag, verified_unix=now, generations=index,
                retained=retained, best=best, round_trip_verified=True, retired=removed)))
            os.replace(tmp_receipt, receipt)
            sync_dir(folder)
            print("Recovery round trip verified. Retired", removed, "superseded generations.")
        else:
            print("Dry run only", tag, len(selected), "recovery points")
    return tag


def import_points(src, jobs, head, *, store=STORE):
    meta = json.loads((src / "status.json").read_text())
    if meta.get("purpose") != "recovery" or meta.get("commit") != head:
        raise ValueError("Expected a recovery release for this revision")
    wanted = {Recovery(job, store=store, commit=head).key for job in jobs}
    matched = 0
    groups = meta.get("retained") or {key: [item] for key, item in meta["generations"].items()}
    entries = [(key, pair) for key, values in groups.items() for pair in values]
    for key, (name, sha) in entries:
        if key not in wanted:
            continue
        if not re.fullmatch(r"g[0-9]{16}", name):
            raise ValueError("Invalid generation")
        path = src / "points" / key / name
        verify(path, key, head)
        if digest(path / "snapshot.json") != sha:
            raise ValueError("Snapshot manifest mismatch")
        dest = Path(store) / key / name
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if dest.exists():
            verify(dest, key, head)
            if digest(dest / "snapshot.json") != sha:
                raise ValueError("Refusing to replace a local generation")
        else:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                copy = Path(tmp) / name
                shutil.copytree(path, copy, symlinks=True)
                verify(copy, key, head)
                copy.rename(dest)
                sync_dir(dest.parent)
        matched += 1
    if not matched:
        raise ValueError("No matching jobs in recovery release")
    print("Verified", matched, "matching restart points")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--flush", action="store_true", help="Skip the two-hour interval check")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--import-from", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9-]{1,60}", args.stage):
        parser.error("Invalid stage")
    stage = ROOT / "runs" / args.stage
    rows = json.loads((stage / "jobs.json").read_text())
    head = run("git", "rev-parse", "HEAD")
    if args.import_from:
        import_points(args.import_from, rows, head)
    else:
        backup(stage, rows, head, upload=args.upload, flush=args.flush)
