import unittest
import numpy as np
from p3.v2.analysis import paired,relation

class Bootstrap(unittest.TestCase):
    def test_reversal(self):
        a=np.tile(np.arange(4),(6,1))
        r=relation(a,a,1)
        self.assertAlmostEqual(r['spearman'],-1.)
        self.assertEqual(len(r['reversed_pairs']),6)
        self.assertEqual(r['undefined'],0)
        t=relation(a,a*0,1)
        self.assertIsNone(t['spearman'])
        self.assertIsNone(t['interval'])
        self.assertEqual(t['ties'],6)
    def test_zero(self):
        a=np.tile(np.array([-1,1]*5)[:,None,None],(1,3,8))
        r=paired(a,a*0,1)
        self.assertFalse(r['benefit'])
        self.assertLess(r['interval'][0],0)
        self.assertGreater(r['interval'][1],0)
