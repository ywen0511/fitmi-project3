import sys,time,os,torch
from v2_drill import drill
from p3.v2.devices import free,alone
from p3.v2.data import Cohort
from p3.v2.runtime import Cell
from p3.v2.neural import train
d=Cohort('development')
if not free():raise SystemExit(75)
os.environ['CUDA_VISIBLE_DEVICES']=u=free()[0]
original=Cell.cuda
def reuse(self):
    if not torch.cuda.is_initialized():return original(self)
    assert alone(u)
    self.device='cuda';self.gpu_start=time.time()
    if getattr(self,'cuda_rng',None) is not None:torch.cuda.set_rng_state(self.cuda_rng)
Cell.cuda=reuse
drill('development-5',lambda c:train(c,d,[64,16],True),1)
