import os
from p3.v1.devices import free,alone
from p3.v1.data import Cohort
from p3.v1.neural import fit
from p3.v1.runtime import Cell
from v1_drill import drill
import torch
import sys
name=sys.argv[1] if len(sys.argv)>1 else 'gru'
d=Cohort('panel' if name=='gru' else 'study')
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
drill('panel-gru' if name=='gru' else 'tune-'+name+'-64',lambda c:fit(c,d,name,True),1)
