"""Continuous time backbones. Piecewise causal integration on each event interval."""
import torch
from torch import nn
from torchdiffeq import odeint
import torchcde

class ODERNN(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.field=nn.Sequential(nn.Linear(w,w),nn.Tanh(),nn.Linear(w,w),nn.Tanh())
        self.update=nn.GRUCell(w,w)
    def zero(self,h):return torch.zeros_like(h)
    def forward(self,x,h,z,dt,valid):
        span=dt.log1p()[:,None]/4
        flow=odeint(lambda t,y:self.field(y)*span,h,h.new_tensor([0.,1.]),
                    rtol=1e-5,atol=1e-7,method='rk4',options=dict(step_size=.25))[-1]
        return self.update(x,flow),flow

class Field(nn.Module):
    def __init__(self,w,c):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(w,w*c),nn.Tanh())
        self.c=c
    def forward(self,t,h):
        return self.f(h).reshape(len(h),h.size(1),self.c)/self.c**.5

class CDE(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.channel=nn.Linear(w,12)
        self.field=Field(w,13)
    def zero(self,h):return h.new_zeros((*h.shape[:-1],13))
    def forward(self,x,h,z,dt,valid):
        control=torch.cat([z[:,:1]+dt.log1p()[:,None]/4,self.channel(x).tanh()],1)
        line=torchcde.LinearInterpolation(torch.stack([z,control],1))
        path=torchcde.cdeint(X=line,func=self.field,z0=h,t=line.interval,adjoint=False,
                             method='rk4',options=dict(step_size=.25),rtol=1e-5,atol=1e-7)
        return path[:,-1],control

def backbone(m,w,context):
    if m in (7,8):
        from .structured import Structured
        return Structured(m,w)
    if m in (9,15):
        from .selective import Selective
        return Selective(m,w,context)
    if m==10:return ODERNN(w)
    if m==20:return CDE(w)
    raise ValueError(m)
