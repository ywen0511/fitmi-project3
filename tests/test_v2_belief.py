import unittest
import numpy as np
import torch
from types import SimpleNamespace
from p3.v2.belief import Joint
from p3.v2.mechanism import forward
from p3 import protocol as pr

class CheckPosterior(unittest.TestCase):
    def test_measured(self):
        torch.set_num_threads(1)
        d=SimpleNamespace(mean=np.array([1.,2.]),sd=np.array([1.,.7]))
        p=np.tile([.5,.3,.01,20.,.02,.003,.2,-.1,.2,130.,0.,.03],(20,1))
        q=p.copy();q[:,7]=.3
        ids=np.arange(10)
        r=torch.tensor(np.stack([p[:10],q[:10]])[None])
        bank=r,r.new_zeros(1),r.new_zeros(1)
        t=Joint(d,bank)
        rows=np.empty((0,13))
        events=[]
        for j,test,m in [(0,True,.25),(0,False,3.),(1,False,0.),(7,False,6.),(14,True,.25)]:
            a=np.full(10,m)
            y=np.linspace(.2,1.,10)
            t.assimilate(torch.tensor(a[None]),j,test,torch.tensor(y[None]))
            events.append(np.r_[j,float(test),a,y])
        for i,b in enumerate((p,q)):
            loss,state,total,_=forward(np.zeros(8),b,rows,np.array(events),ids,d.mean,d.sd,pr.NOISE,np.ones(8))
            np.testing.assert_allclose(t.r[0,i].numpy(),state,rtol=1e-6,atol=1e-7)
            self.assertAlmostEqual(float(t.logmass[0,i,0]),-loss,places=5)
            self.assertAlmostEqual(float(t.total[0,i,0]),total,places=5)
        self.assertFalse(torch.allclose(t.summary(2)[0][:,30:40],torch.full((1,10),.1)))
