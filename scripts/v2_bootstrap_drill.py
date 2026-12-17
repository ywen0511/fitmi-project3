"""Test every fold training history against the environment's own preprocessing."""
from p3.v2.folds import cohort
from p3.v2.fork import source
from p3.v2.data import Cohort
import numpy as np

for f in (1,0):
    d=cohort('study',f)
    e=cohort('environment',f)
    ref=Cohort('environment',f)
    before=e.train.copy()
    idx=source(e,d,d.train)
    for i,j in zip(d.train,idx):
        np.testing.assert_allclose(e.rows[j],ref.rows[j],rtol=1e-9,atol=1e-9)
        np.testing.assert_equal(e.rows[j][:,[1,2,3,5,6]],d.rows[i][:,[1,2,3,5,6]])
    assert np.array_equal(before,e.train) and not set(e.rows).intersection(ref.test)
    assert not set(e.f.person).intersection(ref.test)
    print(f,len(idx),'histories, with',len(set(d.train)-set(e.origin)),'out of bootstrap, passed')
