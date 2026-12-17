"""Admission control for new scientific work. Never block recovery, restore or publication."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


def check(paths, quota_root=None, quota_bytes=None):
    seen = set()
    allowed = True
    for path in paths:
        path = Path(path).resolve()
        while not path.exists():
            path = path.parent
        device = path.stat().st_dev
        if device in seen:
            continue
        seen.add(device)
        usage = shutil.disk_usage(path)
        # Use space available to ordinary users, excluding reserved blocks.
        capacity = usage.used + usage.free
        if capacity <= 0 or usage.used * 5 >= capacity * 4:
            print("Storage at or above 80%. Defer new jobs on", path, file=sys.stderr)
            allowed = False
    if quota_bytes is not None or quota_root is not None:
        if not quota_root or not Path(quota_root).is_dir() or not quota_bytes or int(quota_bytes) <= 0:
            raise ValueError("Set both P3_QUOTA_ROOT and a positive P3_QUOTA_BYTES")
        used = int(subprocess.check_output(
            ["du", "-sk", str(Path(quota_root).resolve())], text=True).split()[0]) * 1024
        if used * 5 >= int(quota_bytes) * 4:
            print("Project quota at or above 80%. Defer new jobs.", file=sys.stderr)
            allowed = False
    return allowed


if __name__ == "__main__":
    paths = [Path.cwd() / "runs", os.environ["P3_MODEL_CACHE"], os.environ["UCB_PROJ_ENV"]]
    if not check(paths, os.getenv("P3_QUOTA_ROOT"), os.getenv("P3_QUOTA_BYTES")):
        sys.exit(75)
