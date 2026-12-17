"""Small single-head Mamba-3 SISO recurrence using portable PyTorch operations.
Implements the rotary trapezoidal update in mamba-ssm 2.3.2.post1.
"""
import torch
from torch import nn
from torch.nn import functional as F
class Mamba3(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Linear(16,45,bias=False)
  self.out=nn.Linear(16,16,bias=False)
  self.dt=nn.Parameter(torch.tensor(-3.))
  self.skip=nn.Parameter(torch.ones(1))
  self.q=nn.RMSNorm(4);self.k=nn.RMSNorm(4)
  self.bias=nn.Parameter(torch.ones(2,4))
 def forward(self,x):
  z,v,q,k,a,dt,mix,theta=self.proj(x).split([16,16,4,4,1,1,1,2],-1)
  dt=F.softplus(dt+self.dt)
  angle=(theta.tanh()*torch.pi*dt).cumsum(1)
  def rotate(r):
   left,right=r.chunk(2,-1)
   return torch.cat([left*angle.cos()-right*angle.sin(),left*angle.sin()+right*angle.cos()],-1)
  q=rotate(self.q(q)+self.bias[0]);k=rotate(self.k(k)+self.bias[1])
  decay=(-F.softplus(a).clamp_min(1e-4)*dt).exp()
  mix=mix.sigmoid()
  old=state=0.
  for i in range(x.shape[1]):
   kv=v[:,i,:,None]*k[:,i,None,:]
   alpha=decay[:,i,:,None];h=dt[:,i,:,None];w=mix[:,i,:,None]
   state=alpha*(state+h*(1-w)*old)+h*w*kv
   old=kv
  y=(state*q[:,-1,None,:]).sum(-1)+self.skip*v[:,-1]
  return self.out(y*F.silu(z[:,-1]))[:,None]
