"""Coordinator-side delayed publication of a reviewed pilot revision and its artifacts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from publish import ROOT, REPO, guard, run
from snapshot import backup

BRANCH = "codex/project3-pilot"
REF = "refs/heads/" + BRANCH


def ensure_source(head):
    """Only push a clean, pinned pilot branch. Never force or switch revisions."""
    if run("git", "rev-parse", "HEAD") != head or run("git", "branch", "--show-current") != BRANCH:
        raise RuntimeError("Resume from the original pilot branch and commit")
    if run("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files changed in the locked checkout")
    remote = run("git", "remote", "get-url", "--push", "--all", "origin")
    if remote not in {prefix + REPO + suffix for prefix in ("https://github.com/", "git@github.com:")
                      for suffix in ("", ".git")}:
        raise RuntimeError("Wrong Git push target")
    guard()
    url = "https://github.com/" + REPO + ".git"
    git = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]
    tip = run(*git, "ls-remote", "--heads", url, REF).split()
    if tip and tip[0] == head:
        return
    if tip:
        run(*git, "fetch", "--no-tags", url, REF)
        if subprocess.run(["git", "merge-base", "--is-ancestor", head, "FETCH_HEAD"],
                          cwd=ROOT, check=False).returncode == 0:
            return
    run(*git, "push", url, head + ":" + REF)


def write_status(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def deliver(folder, head, final):
    ensure_source(head)
    jobs = folder / "jobs.json"
    if jobs.exists():
        backup(folder, json.loads(jobs.read_text()), head, upload=True, flush=final)
    if final:
        run(sys.executable, "scripts/publish.py", folder.name, "--upload")


def retry(folder, record):
    try:
        deliver(folder, record["commit"], True)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print("Upload pending for", folder.name, type(exc).__name__,
              "Check GitHub write access, connectivity and the pinned revision.", flush=True)
        return False
    write_status(folder / "delivery.json", dict(record, state="uploaded", uploaded=time.time()))
    print("Published", folder.name, "and verified remote asset hashes.", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--active", action="store_true")
    mode.add_argument("--queue", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-z][a-z0-9-]{1,60}", args.stage):
        parser.error("Invalid stage ID")
    os.umask(0o077)
    os.environ.update(GH_HOST="github.com", GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1",
                      GIT_TERMINAL_PROMPT="0")
    folder = ROOT / "runs" / args.stage
    if folder.is_symlink() or folder.parent.is_symlink() or not folder.is_dir():
        parser.error("Expected a local stage")
    if args.active:
        head = (folder / "source.sha").read_text().strip()
        try:
            deliver(folder, head, False)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
            print("Recovery upload deferred. Keep training and preserve shared checkpoints.", flush=True)
            return 75
        return 0
    state = folder / "delivery.json"
    with (folder / "delivery.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A delivery coordinator already owns this stage.")
            return 0
        if args.queue and not state.exists():
            head = json.loads((folder / "export/status.json").read_text())["commit"]
            if head != run("git", "rev-parse", "HEAD"):
                raise RuntimeError("Export and source revision differ")
            pin = folder / "source.sha"
            if pin.exists() and pin.read_text().strip() != head:
                raise RuntimeError("Submission and final revision differ")
            write_status(state, dict(state="pending", stage=args.stage, commit=head, queued=time.time()))
        record = json.loads(state.read_text())
        if record["state"] == "uploaded":
            return 0
        if record["state"] != "pending" or record["stage"] != args.stage:
            raise RuntimeError("Invalid pending record")
        end = time.monotonic() + 72 * 3600
        while not retry(folder, record):
            if not args.watch or time.monotonic() >= end:
                return 75
            time.sleep(300)
        return 0


if __name__ == "__main__":
    sys.exit(main())
