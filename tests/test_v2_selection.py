import unittest
from p3.v2.selection import winners,ranks,pareto
import numpy as np

class Ranking(unittest.TestCase):
    def test_frontier(self):
        self.assertEqual(pareto(np.array([[1,2],[2,1],[2,3]])),[0,1])
        np.testing.assert_equal(ranks([[0,1],[0,2]]),[[.75,.5],[.75,1.]])
    def test_masked(self):
        rows={i:dict(eligible=i in (2,3),axes=[0,1,2,3],crps=1,seconds=i) for i in range(1,22)}
        self.assertEqual(winners(rows),[2,None,None,None,None])
        rows[3]['crps']=.5
        self.assertEqual(winners(rows)[0],3)
        rows[3]['eligible']=False
        self.assertEqual(winners(rows)[0],2)
    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError,'invalid ranking'):ranks([[1,np.nan]])
