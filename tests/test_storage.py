"""No network. Simulate the public GitHub API at the CLI boundary with synthetic files."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from p3.recovery import ROOT, Recovery
sys.path.insert(0, str(ROOT / "scripts"))
import publish
from snapshot import backup, import_points
from storage import check
from restore import restore
from cryptography.exceptions import InvalidTag


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.stage = self.base / "pilot-stage"
        self.stage.mkdir()
        self.store = self.base / "storage"
        self.remote = self.base / "assets"
        self.remote.mkdir()
        self.job = {"kind": "twins", "model": "mock", "seed": 1701, "fold": 0}
        self.head = "a" * 40
        self.ck = Recovery(self.job, store=self.store, commit=self.head)
        self.key = self.base / "keys" / "test.key"
        self.enterContext(patch.dict(os.environ, P3_RELEASE_KEY_FILE=str(self.key)))
        self.repo = dict(full_name=publish.REPO, id=publish.REPO_ID, private=False,
                         visibility="public", fork=False, permissions={"push": True})
        self.draft = True
        self.tag = None
        self.enterContext(patch("publish.print"))  # Never print mocked release URLs as real links.
        self.enterContext(patch("publish.api", side_effect=self.api))
        self.enterContext(patch("publish.run", side_effect=self.run_cli))
        self.enterContext(patch("publish.release", side_effect=self.release))
        self.enterContext(patch("rotation.release", side_effect=self.release))

    def save(self, i, best=False):
        return self.ck.save({"step": i}, lambda path: (path / "state.json").write_text(
            json.dumps({"step": i, "test": "synthetic-marker"})), is_best=best)

    def api(self, suffix=""):
        if not suffix:
            return self.repo
        if suffix.startswith("/commits/"):
            return {"sha": self.head}
        self.assertEqual(suffix, "/releases/42")
        return dict(tag_name=self.tag, target_commitish=self.head, draft=self.draft,
                    assets=[dict(name=p.name, size=p.stat().st_size, digest="sha256:" + publish.sha(p))
                            for p in self.remote.iterdir()])

    def run_cli(self, *args):
        if args[0] == "git":
            return ""
        if args[1] == "api":
            return json.dumps([[{"tag_name": self.tag, "id": 42}]] if self.tag else [[]])
        self.assertEqual(args[1:3], ("release", "view"))
        return '{"databaseId":42}'

    def release(self, command, tag, *args):
        if command == "create":
            self.tag = tag
        self.assertEqual(tag, self.tag)
        if command == "upload":
            src = Path(args[0])
            self.assertEqual(src.suffix, ".siv")
            self.assertNotIn(b"synthetic-marker", src.read_bytes())
            shutil.copyfile(src, self.remote / src.name)
        elif command == "edit":
            self.draft = False
        elif command == "download":
            self.assertFalse(self.draft)
            shutil.copytree(self.remote, Path(args[1]), dirs_exist_ok=True)

    def send(self):
        return backup(self.stage, [self.job], self.head, store=self.store, upload=True, flush=True)

    def test_public_roundtrip_best_and_newest_two(self):
        paths = [self.save(i, best=i in (1, 3)) for i in range(1, 8)]
        self.assertTrue(self.send())
        self.assertEqual(set(self.ck.generations()), {paths[2], paths[5], paths[6]})
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        self.assertTrue((self.remote / "manifest.json.siv").exists())
        dest = self.base / "restored"
        restore(self.remote, dest)
        new_store = self.base / "new-node"
        import_points(dest, [self.job], self.head, store=new_store)
        fresh = Recovery(self.job, store=new_store, commit=self.head)
        self.assertEqual([p.name for p in self.ck.generations()], [p.name for p in fresh.generations()])
        self.assertEqual(json.loads((fresh.latest() / "state.json").read_text())["step"], 7)
        receipt = json.loads((self.stage / "last-recovery.json").read_text())
        self.assertTrue(receipt["round_trip_verified"])
        self.assertEqual(receipt["retired"], 4)

    def test_failed_readback_keeps_every_generation_then_retries(self):
        for n in range(5):
            self.save(n)
        def corrupt(tag, dest):
            shutil.copytree(self.remote, dest, dirs_exist_ok=True)
            (dest / "manifest.json.siv").write_bytes(b"corrupt")
        with patch("rotation.download", side_effect=corrupt), self.assertRaises(InvalidTag):
            self.send()
        self.assertEqual(len(self.ck.generations()), 5)
        self.assertFalse((self.stage / "last-recovery.json").exists())
        self.assertTrue(self.send())
        self.assertEqual(len(self.ck.generations()), 2)

    def test_save_during_transfer_is_untouched(self):
        for n in range(4):
            self.save(n)
        def download(tag, dest):
            self.save(5, best=True)
            shutil.copytree(self.remote, dest, dirs_exist_ok=True)
        with patch("rotation.download", side_effect=download):
            self.send()
        self.assertEqual(len(self.ck.generations()), 3)
        self.assertEqual(json.loads((self.ck.latest() / "metrics.json").read_text())["step"], 5)

    def test_identity_and_shell_gate(self):
        for public in (True, False):
            self.repo.update(visibility="public" if public else "private", private=not public)
            publish.guard()
            result = "\t".join([publish.REPO, str(publish.REPO_ID), str(not public).lower(),
                                self.repo["visibility"], "false", "true"])
            subprocess.run(["bash", "-ec", 'gh() { echo "$RESULT"; }; source scripts/private.sh'],
                           env=dict(os.environ, RESULT=result), cwd=ROOT, check=True)
        for key, wrong in (("id", 1), ("fork", True), ("permissions", {"push": False})):
            with patch.dict(self.repo, {key: wrong}), self.assertRaises((RuntimeError, PermissionError)):
                publish.guard()

    def test_normal_result_release_and_wrong_key(self):
        data = self.stage / "export"
        data.mkdir()
        (data / "status.json").write_text(json.dumps(dict(state="complete", commit=self.head)))
        (data / "metrics.json").write_text('{"test":"synthetic-marker"}')
        assets = publish.pack(data, self.stage / "parts", "results-test", self.head, limit=4096)
        publish.publish("results-test", assets, self.head)
        first = {p.name: publish.sha(p) for p in self.remote.iterdir()}
        publish.publish("results-test", assets, self.head)
        self.assertEqual(first, {p.name: publish.sha(p) for p in self.remote.iterdir()})
        restore(self.remote, self.base / "recovered")
        self.assertEqual((self.base / "recovered/metrics.json").read_bytes(),
                         (data / "metrics.json").read_bytes())
        self.key.write_bytes(os.urandom(64))
        with self.assertRaises(InvalidTag):
            restore(self.remote, self.base / "wrong-key")

    def test_admission_independent_of_storage(self):
        usage = type(shutil.disk_usage(self.base))
        for used in (0, 79, 80, 90, 100):
            with patch("storage.shutil.disk_usage", return_value=usage(100, used, 100-used)):
                self.assertTrue(check([self.base], self.base, 1))
        with patch("storage.shutil.disk_usage", side_effect=OSError):
            self.assertTrue(check([self.base], self.base, 0))
