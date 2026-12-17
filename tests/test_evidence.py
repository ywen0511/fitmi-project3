import json
import sys
import tempfile
import unittest
from pathlib import Path
from p3.cohort import ROOT
sys.path.insert(0, str(ROOT / "scripts"))
from evidence import check_export
from publish import sha


class EvidenceTests(unittest.TestCase):
    def test_checkpoint_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            job = {"checkpoint": True}
            for name in ("metrics.json", "provenance.json"):
                (folder / name).write_text('{"example": 1}')
            self.assertTrue(check_export(folder, job)[0])
            state = folder / "model.npz"
            state.write_bytes(b"test payload")
            manifest = folder / "checkpoint.json"
            manifest.write_text(json.dumps(dict(files={state.name: sha(state)}, reload_command="test")))
            errors, initial = check_export(folder, job)
            self.assertFalse(errors)
            (folder / "metrics.json").write_text('{"example": 2}')
            self.assertNotEqual(initial, check_export(folder, job)[1])
            state.write_bytes(b"changed")
            self.assertTrue(check_export(folder, job)[0])
            state.unlink()
            self.assertTrue(check_export(folder, job)[0])
            manifest.write_text("broken")
            self.assertTrue(check_export(folder, job)[0])
            manifest.write_text(json.dumps(dict(files={"../outside": "test"}, reload_command="test")))
            self.assertTrue(check_export(folder, job)[0])
