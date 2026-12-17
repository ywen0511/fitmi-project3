import os
from p3.v1.devices import free,alone
from p3.v1.data import Cohort
from p3.v1.neural import fit
from p3.v1.runtime import Cell
from v1_drill import drill
import torch
d=Cohort('panel')
allowed=free()
if not allowed:raise SystemExit(75)
os.environ['CUDA_VISIBLE_DEVICES']=uid=allowed[0]
original=Cell.cuda
def reuse(self):
    if not torch.cuda.is_initialized():return original(self)
    assert alone(uid)
    import time
    self.device='cuda'
    self.gpu_start=time.time()
    if getattr(self,'cuda_rng',None) is not None:torch.cuda.set_rng_state(self.cuda_rng)
Cell.cuda=reuse
drill('panel-gru',lambda c:fit(c,d,'gru',True),1)
