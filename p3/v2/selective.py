"""Load the locked upstream SISO and Mamba2Simple modules offline, without CUDA extension init."""
import os,sys,types,functools
from pathlib import Path
import torch
from torch import nn
from .grid import DIR
from p3.recovery import digest

@functools.lru_cache(None)
def upstream():
    root=Path(os.environ['V2_ROOT'])/'upstream'
    for line in (DIR/'mamba.lock').read_text().splitlines():
        sha,path=line.split()
        if digest(root/path)!=sha:raise ValueError('upstream hash')
    m=types.ModuleType('mamba_ssm')
    m.__path__=[str(root/'mamba_ssm')]
    sys.modules['mamba_ssm']=m
    from mamba_ssm.modules.mamba2_simple import Mamba2Simple
    from mamba_ssm.modules.mamba3 import Mamba3
    return {9:Mamba2Simple,15:Mamba3}

class Selective(nn.Module):
    def __init__(self,m,w,n):
        super().__init__()
        self.n=n
        self.core=upstream()[m](d_model=w,expand=2,d_state=64,headdim=64,chunk_size=64,
            **({'use_mem_eff_path':False} if m==9 else {'is_mimo':False}))
    def zero(self,h):
        return h.new_zeros((*h.shape[:-1],self.n,h.size(-1)+1))
    def forward(self,x,h,z,dt,valid):
        # Keep real tokens contiguous on the left. Padding never precedes a real token.
        count=z[:,:,-1].sum(1).long()
        z=torch.where((count==self.n)[:,None,None],z.roll(-1,1),z)
        pos=count.clamp_max(self.n-1)
        rows=torch.arange(len(x),device=x.device)
        out=z.clone()
        out[rows,pos,:-1]=x
        out[rows,pos,-1]=1
        y=self.core(out[:,:,:-1].contiguous())
        return y[rows,pos],out
