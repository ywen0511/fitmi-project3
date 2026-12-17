"""Independent closed-form SISO recurrence and small feasible action support."""
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from p3.mamba import Mamba3
from p3.v1.ppo import choose,likelihood
from p3.v1.schedule import build


class Numerical(unittest.TestCase):
    def test_siso_weighted_convolution(self):
        torch.manual_seed(7101)
        m=Mamba3().double()
        x=torch.randn(7,16,16,dtype=torch.float64)
        gate,v,q,k,a,step,mix,theta=m.proj(x).split([16,16,4,4,1,1,1,2],-1)
        h=F.softplus(step+m.dt)
        angles=torch.cumsum(h*theta.tanh()*torch.pi,dim=1)
        rot=torch.polar(torch.ones_like(angles),angles)
        def rotate(y):
            z=torch.complex(*y.chunk(2,-1))*rot
            return torch.cat((z.real,z.imag),-1)
        q=rotate(m.q(q)+m.bias[0])
        k=rotate(m.k(k)+m.bias[1])
        # Expand each innovation into its contribution at the final time.
        log_decay=-h*F.softplus(a).clamp_min(1e-4)
        survival=torch.exp(log_decay.sum(1,keepdim=True)-log_decay.cumsum(1))
        w=h*mix.sigmoid()
        w[:,:-1]=w[:,:-1]+h[:,1:]*(1-mix[:,1:].sigmoid())
        att=(k*q[:, -1:]).sum(-1,keepdim=True)
        output=(v*att*survival*w).sum(1)+m.skip*v[:,-1]
        ref=m.out(output*F.silu(gate[:,-1]))
        torch.testing.assert_close(ref,m(x)[:,0],rtol=1e-9,atol=1e-10)

    def test_joint_likelihood(self):
        torch.manual_seed(4101)
        logits=torch.randn(12,70,62,dtype=torch.float64)
        a,token=choose(logits,False)
        lp,_=likelihood(logits,token,False)
        for i,seq in enumerate(token.tolist()):
            np.testing.assert_array_equal(build(seq),a[i].numpy())
            total=180
            value=0.
            for j,k in enumerate(seq):
                if j%10==0:daily=60
                if total<=0:break
                permitted=[*range(min(daily,total)+1),61]
                value+=float(logits[i,j,k]-logits[i,j,permitted].logsumexp(0))
                if k==61:break
                total-=k;daily-=k
            self.assertAlmostEqual(value,float(lp[i]),places=9)
