"""Exercise the permission transition without publishing or using credentials."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from p3.recovery import ROOT
sys.path.insert(0, str(ROOT / "scripts"))
import delivery


class DeferredDelivery(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.folder = self.root / "runs" / "trial"
        (self.folder / "export").mkdir(parents=True)
        self.head = "b" * 40
        self.authorized = False
        self.calls = []
        (self.folder / "source.sha").write_text(self.head)
        (self.folder / "jobs.json").write_text('[{"kind":"mock"}]')
        (self.folder / "export/status.json").write_text(json.dumps(
            {"commit": self.head, "state": "complete"}))
        self.enterContext(patch("delivery.ROOT", self.root))
        self.enterContext(patch("delivery.run", side_effect=self.run_cli))
        self.enterContext(patch("delivery.guard", side_effect=self.guard))
        self.snapshot = self.enterContext(patch("delivery.backup"))
        self.enterContext(patch.dict(os.environ))

    def guard(self):
        if not self.authorized:
            raise PermissionError("read only")

    def run_cli(self, *args):
        if args[:2] == ("git", "rev-parse"):
            return self.head
        if args[:2] == ("git", "branch"):
            return "codex/project3-pilot"
        if args[:2] == ("git", "status"):
            return ""
        if args[:2] == ("git", "remote"):
            return "https://github.com/ywen0511/fitmi-project3.git"
        if "ls-remote" in args:
            return ""
        self.calls.append(args)
        return ""

    def invoke(self, option):
        with patch.object(sys, "argv", ["delivery.py", "trial", option]):
            return delivery.main()

    def test_wait_then_publish_without_rerunning_jobs(self):
        self.assertEqual(self.invoke("--active"), 75)
        self.assertEqual(self.invoke("--queue"), 75)
        receipt = self.folder / "delivery.json"
        self.assertEqual(json.loads(receipt.read_text())["state"], "pending")
        self.assertFalse(self.calls)
        self.snapshot.assert_not_called()
        def grant(seconds):
            self.assertEqual(seconds, 300)
            self.authorized = True
        with patch("delivery.time.sleep", side_effect=grant):
            self.assertEqual(self.invoke("--watch"), 0)
        self.assertEqual(json.loads(receipt.read_text())["state"], "uploaded")
        self.assertEqual(self.invoke("--once"), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("push", self.calls[0])
        self.assertEqual(self.calls[0][-1], self.head + ":refs/heads/codex/project3-pilot")
        self.assertNotIn("--force", self.calls[0])
        self.assertEqual(self.calls[1][1:], ("scripts/publish.py", "trial", "--upload"))
        self.snapshot.assert_called_once()

    def test_revision_change_keeps_pending(self):
        self.assertEqual(self.invoke("--queue"), 75)
        self.authorized = True
        self.head = "d" * 40
        self.assertEqual(self.invoke("--once"), 75)
        self.assertFalse(self.calls)
        self.assertEqual(json.loads((self.folder / "delivery.json").read_text())["state"], "pending")

    def test_anonymous_read_guard(self):
        script = """set -eu
gh() { return 1; }
curl() { echo "$METADATA"; }
source scripts/read_access.sh
test "$P3_READER" = anonymous
"""
        for public, repo_id, ok in [(True, 1499827552, True), (False, 1499827552, False),
                                    (True, 1, False)]:
            meta = dict(id=repo_id, full_name=delivery.REPO, fork=False,
                        visibility="public" if public else "private")
            result = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True,
                                    env=dict(os.environ, METADATA=json.dumps(meta), UCB_PYTHON=sys.executable))
            self.assertEqual(result.returncode == 0, ok)
