"""S4 bilinear DPLR and S5 diagonal MIMO ZOH, with event-dependent steps."""
import os,sys,functools
from pathlib import Path
import torch
from torch import nn
from .grid import DIR
from p3.recovery import digest

@functools.lru_cache(None)
def upstream():
    root=Path(os.environ['V2_ROOT'])/'upstream'
    for line in (DIR/'s5.lock').read_text().splitlines():
        h,name=line.split()
        if digest(root/name)!=h:raise ValueError('unexpected S5 module')
    sys.path.insert(0,str(root))
    import s5.s5_model as s5
    return s5

def real(x):return torch.view_as_real(torch.as_tensor(x).resolve_conj()).float()
def cm(x):return torch.view_as_complex(x.contiguous())

class Structured(nn.Module):
    def __init__(self,m,w):
        super().__init__()
        self.m=m;self.n=n=w//4 if m==7 else w
        lam,p,b,_,_=upstream().make_DPLR_HiPPO(n)
        self.logD=nn.Parameter(torch.linspace(-6,-3,w))
        self.gate=nn.Parameter(torch.ones(w))
        self.real=nn.Parameter(torch.tensor(-lam.real).float().log())
        self.imag=nn.Parameter(torch.tensor(lam.imag).float())
        if m==7:
            self.p=nn.Parameter(real(p))
            self.B=nn.Parameter(real(b))
        else:self.B=nn.Parameter(torch.randn(n,w,2)/w**.5)
        self.C=nn.Parameter(torch.randn(w,n,2)/n**.5)
    def zero(self,h):
        shape=(*h.shape,self.n,2) if self.m==7 else (*h.shape[:-1],self.n,2)
        return h.new_zeros(shape)
    def forward(self,x,h,z,dt,valid):
        s=cm(z);lam=torch.complex(-self.real.exp(),self.imag)
        step=(1+dt.log1p()[:,None])*self.logD.exp()
        if self.m==7:
            p=cm(self.p)
            v=step[...,None]*.5
            rhs=2*s+step[...,None]*x[...,None]*cm(self.B)
            inv=1/(1-v*lam)
            low=v*p*inv
            temp=inv*rhs
            coeff=(p.conj()*temp).sum(-1,keepdim=True)/(1+(p.conj()*low).sum(-1,keepdim=True))
            nxt=temp-low*coeff-s
            y=(cm(self.C)*nxt).sum(-1).real
        else:
            a=(lam*step).exp()
            nxt=a*s+(a-1)/lam*(x.to(lam.dtype)@cm(self.B).T)
            y=(nxt@cm(self.C).T).real
        return y+x*self.gate,torch.view_as_real(nxt)
