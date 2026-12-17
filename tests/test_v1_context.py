import unittest
import numpy as np
from p3.study import history

class Context(unittest.TestCase):
    def test_exposure_without_measurement(self):
        p=np.ones((20,12))
        p[:,9]=100
        p[:,10]=0
        a=np.zeros((2,13))
        a[:,2]=[1,2]
        a[:,3]=[0,1]
        a[:,4]=.5
        a[:,8]=[-1,0]
        def run():
            return history(a,p,2,np.zeros(2),np.ones(2))[1]
        first=run()
        a[0,5]=1e7
        np.testing.assert_array_equal(first,run())
        a[0,4]=0.
        self.assertFalse(np.array_equal(first,run()))
        a[0,4]=.5
        a[1,5]=3.
        self.assertFalse(np.array_equal(first,run()))
