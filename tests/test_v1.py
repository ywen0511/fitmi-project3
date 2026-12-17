import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from unittest.mock import patch
from p3.v1.grid import build,library
from p3.protocol import validate,fixed
class Acceptance(unittest.TestCase):
    def test_destination(self):
        import delivery
        with patch.object(delivery,'run',side_effect=['a',delivery.BRANCH,'','https://github.com/other/other.git']),patch.object(delivery,'guard') as guard:
            with self.assertRaisesRegex(RuntimeError,'Wrong Git push target'):delivery.ensure_source('a')
            guard.assert_not_called()
    def test_clock(self):
        x=fixed('P2');x[0,0]=.5
        with self.assertRaises(ValueError):validate(x,integral=True)
        self.assertEqual(len(library()),32)
    def test_grid(self):
        jobs=build()
        self.assertEqual(sum(j['kind']=='cem' for j in jobs.values()),27)
        self.assertEqual(len(jobs),250)
        self.assertEqual(sum(j['kind']=='ppo' for j in jobs.values()),12)
