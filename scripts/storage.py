"""Report storage for operators. Occupancy and quota never gate experiments."""
import os
from pathlib import Path
import shutil


def check(paths, quota_root=None, quota_bytes=None):
    seen = set()
    for raw in paths:
        try:
            path = Path(raw).resolve()
            while not path.exists() and path != path.parent:
                path = path.parent
            device = path.stat().st_dev
            if device in seen:
                continue
            seen.add(device)
            print("Storage available (bytes)", shutil.disk_usage(path).free)
        except OSError as error:
            print("Storage telemetry unavailable", type(error).__name__)
    return True


if __name__ == "__main__":
    check([Path.cwd() / "runs", os.environ.get("P3_MODEL_CACHE", "."),
           os.environ.get("UCB_PROJ_ENV", ".")])
