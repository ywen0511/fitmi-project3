import unittest,numpy as np
from p3.v2.forecast import donors,surrogate
from p3.v2.data import Cohort,split_rows
from copy import copy

class TestBlind(unittest.TestCase):
    def test_future(self):
        d=Cohort('inner')
        support=donors(d)
        i=int(d.train[0])
        source=next(t for candidates in support.values() for t in candidates if t[0]!=i)
        a,index=surrogate(d,i,source)
        altered=copy(d)
        altered.rows=dict(d.rows)
        altered.rows[i]=d.rows[i].copy()
        end=len(split_rows(d.rows[i])[0])
        altered.rows[i][end:,3:]=12345.
        altered.rows[source[0]]=d.rows[source[0]].copy()
        altered.rows[source[0]][source[2]:,4:6]=54321.
        b,new_index=surrogate(altered,i,source)
        self.assertEqual(index,new_index)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(a[end:,4:6].any())
        self.assertGreater(a[index,3],a[end-1,3])
