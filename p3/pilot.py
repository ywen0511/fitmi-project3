"""Historical P4C parity and fixed-schedule reference. No benchmark training."""
import json,sys
import numpy as np
from .cohort import ROOT,load,episodes,check_files
from .protocol import TASKS,retained_gain,fixed,TEST_DAYS,dose
def reference():
    import torch
    sys.path.insert(0,str(ROOT/'reference'))
    from r5_model import P4C
    from core import simulate
    check_files()
    d=load()
    h=load('p4c_reference')
    p=P4C(episodes(d,h['people'],True),'both',(2,))
    assert p.n==231161 and p.dim==1313 and np.array_equal(p.users,h['people'])
    assert np.array_equal(p.tasks,h['task_names'])
    for x in h['draws'][[0,1999,-1]]:
        c=p.coefficients(torch.as_tensor(x)).numpy()
        full=x[:6]+x[11:131].reshape(20,6)[None,:,:]+x[145:].reshape(146,8)[:,None,:6]
        full[:,:,2]+=(p.between@x[9:11])[:,None]
        slopes=x[7:9]+x[145:].reshape(146,8)[:,6:]
        np.testing.assert_allclose(full[p.ui,p.ti],c[:,:6,0],atol=1e-10,rtol=0)
        np.testing.assert_allclose(slopes[p.ui],c[:,2,1:],atol=1e-10,rtol=0)
        a,b,dt,xo,xi,fo,fl,y,block=p.pk
        cut=b[19]
        pred,state=simulate(c[:20].copy(),a[:20],b[:20],dt[:cut],xo[:cut],xi[:cut],fo[:cut],fl[:cut],block[:cut],np.zeros(cut),np.zeros(cut),np.zeros(20))
        lo=np.array([-8.,-12.,-12.,np.log(.25),-8.,-16.])
        hi=np.array([3.,2.,1.5,np.log(3000.),1.,0.])
        for i in range(20):
            m=0.
            for r in range(a[i],b[i]):
                base,D,k,tau,_,_=np.exp(np.clip(c[i,:6]@xo[r],lo,hi))
                m*=np.exp(-dt[r]/tau)
                if abs(state[r]-m)>1e-10: raise ValueError("state parity")
                if block[r]>=0:
                    if abs(pred[r]-base-m-D*fo[r])>1e-10: raise ValueError("prediction parity")
                    m+=k*fl[r]
    print('PASS: legacy P4C, 3 draws, 1,877 coefficient sets and 20 trajectories per draw')
    return h,p.between
if __name__=='__main__': reference()

