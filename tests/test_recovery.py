import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import unittest
from unittest.mock import patch

from p3.recovery import ROOT, Recovery
sys.path.insert(0, str(ROOT / "scripts"))
from restore import restore
from snapshot import backup, import_points
from seal import seal


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        key_env = patch.dict(os.environ, P3_RELEASE_KEY_FILE=str(self.base / "keys" / "test.key"))
        key_env.start()
        self.addCleanup(key_env.stop)
        self.stage = self.base / "pilot-test"
        self.stage.mkdir()
        self.store = self.base / "store"
        self.head = "a" * 40
        self.job = dict(model="test", seed=1701, fold=0, kind="twins")
        self.ck = Recovery(self.job, store=self.store, commit=self.head)

    def save(self, n, *, best=False):
        def write(d):
            (d / "state.json").write_text(json.dumps({"step": n}))
            (d / "results.jsonl").write_text(json.dumps({"score": n * 2}) + "\n")
        return self.ck.save({"step": n}, write, is_best=best)

    def test_timing_and_interruption(self):
        with patch.dict(os.environ, P3_WORK=str(self.stage)), patch("p3.recovery.time.monotonic") as clock:
            clock.return_value = 0
            self.assertTrue(self.ck.due())
            first = self.save(1)
            clock.return_value = 839
            self.assertFalse(self.ck.due())
            clock.return_value = 840
            self.assertTrue(self.ck.due())
            self.save(2)
            (self.stage / "STOP").touch()
            self.assertTrue(self.ck.due())
            self.assertTrue(self.ck.stopping())
        def fail(d):
            (d / "state.json").write_text("unfinished")
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.ck.save({"step": 3}, fail)
        self.assertEqual(len(self.ck.generations()), 2)
        (self.ck.latest() / "state.json").write_text("corrupted")
        self.assertEqual(self.ck.latest(), first)
        (first / "metrics.json").write_text("corrupted")
        with self.assertRaises(ValueError):
            self.ck.latest()

    def test_forbid_unapproved_files(self):
        for name in ["episodes.npz", "secrets.txt", "checkpoint.pkl"]:
            with self.assertRaises(ValueError):
                self.ck.save({"step": 1}, lambda d: (d / name).write_text("fake"))
        self.assertIsNone(self.ck.latest())

    def test_publish_interval_and_recovery_on_new_node(self):
        restored = []
        def mock_publish(tag, assets, commit):
            remote = self.base / ("remote-" + tag)
            remote.mkdir()
            seal(assets, remote)
            dest = self.base / tag
            restore(remote, dest)
            restored.append(dest)
        def send(t, flush=False):
            return backup(self.stage, [self.job], self.head, store=self.store,
                          upload=True, flush=flush, now=t)
        def download(tag, dest):
            shutil.copytree(self.base / ("remote-" + tag), dest, dirs_exist_ok=True)
        with patch("snapshot.publish", side_effect=mock_publish), patch("rotation.download", side_effect=download):
            self.save(1)
            self.assertTrue(send(0))
            self.save(2)
            self.assertIsNone(send(7199))
            self.assertTrue(send(7200))
            self.assertIsNone(send(7300, True))
            self.save(3)
            self.assertTrue(send(7400, True))
        self.assertEqual(len(restored), 3)
        new_store = self.base / "another-node"
        src = restored[-1]
        with self.assertRaises(ValueError):
            import_points(src, [self.job], "b" * 40, store=new_store)
        with self.assertRaises(ValueError):
            import_points(src, [dict(self.job, fold=1)], self.head, store=new_store)
        for _ in range(2):
            import_points(src, [self.job], self.head, store=new_store)
        resumed = Recovery(self.job, store=new_store, commit=self.head).latest()
        self.assertEqual(json.loads((resumed / "state.json").read_text())["step"], 3)
        self.assertEqual(json.loads((resumed / "results.jsonl").read_text())["score"], 6)

    def test_network_failure_keeps_unsent_generation(self):
        self.save(8)
        with patch("snapshot.publish", side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                backup(self.stage, [self.job], self.head, store=self.store, upload=True)
        self.assertFalse((self.stage / "last-recovery.json").exists())
        self.assertIsNotNone(self.ck.latest())

    def test_batch_warning_and_retry(self):
        import signal
        import subprocess
        import time
        # A real batch shell, dispatcher and worker, without a Slurm installation.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            for directory in ("scripts", "p3", "cluster"):
                (cwd / directory).symlink_to(ROOT / directory, target_is_directory=True)
            (cwd / "sim.py").write_text("""
import json, os, sys, time
from pathlib import Path
from p3.recovery import Recovery
assert Path(sys.prefix).name == "ucb_proj"
assert sys.executable == os.environ["UCB_PYTHON"]
job = json.loads(Path(sys.argv[1]).read_text())
r = Recovery(job, store=Path("shared"))
prev = r.latest()
out = Path(os.environ["P3_EXPORT"])
if not prev:
    Path("ready").touch()
    for _ in range(500):
        if r.stopping():
            r.save({"step": 7}, lambda p: (p/"state.json").write_text('{"next": 8}'))
            sys.exit(75)
        time.sleep(.02)
    sys.exit(2)
step = json.loads((prev/"state.json").read_text())["next"]
(out/"metrics.json").write_text(json.dumps({"resumed": step}))
(out/"provenance.json").write_text('{"source": "test"}')
""")
            env = dict(os.environ, SLURM_ARRAY_TASK_ID="0", SLURM_SUBMIT_DIR=tmp, GIT_DIR=str(ROOT / ".git"))
            for stage in ("first", "retry"):
                folder = cwd / "runs" / stage
                folder.mkdir(parents=True)
                (folder / "jobs.json").write_text(json.dumps([self.job]))
                with subprocess.Popen(["bash", "cluster/worker.sh", stage, "sim.py"],
                                      cwd=cwd, env=env) as child:
                    if stage == "first":
                        for _ in range(500):
                            if (cwd / "ready").exists() or child.poll() is not None:
                                break
                            time.sleep(.01)
                        self.assertTrue((cwd / "ready").exists())
                        child.send_signal(signal.SIGUSR1)
                    self.assertEqual(child.wait(timeout=15), 1 if stage == "first" else 0)
                export = folder / "export/jobs/0"
                outcome = json.loads((export / "outcome.json").read_text())
                if stage == "first":
                    self.assertEqual((outcome["state"], outcome["exit"]), ("failed", 75))
                else:
                    self.assertEqual(outcome["state"], "complete")
                    self.assertEqual(json.loads((export / "metrics.json").read_text())["resumed"], 8)
