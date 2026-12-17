"""Local-only CUDA and candidate rollout benchmark. Exit immediately after measurement."""
import os,sys,time,json
import torch
from p3.v2.devices import free,alone
from p3.v2.grid import CFG
from p3.v2.runtime import dump
from pathlib import Path
if not free():raise SystemExit(75)
u=free()[0]
os.environ['CUDA_VISIBLE_DEVICES']=u
start=time.monotonic()
assert torch.cuda.is_available() and torch.cuda.device_count()==1
torch.manual_seed(2101)
m=torch.nn.GRU(16,64,2,batch_first=True).cuda()
x=torch.randn(128,32,16,device='cuda')
loss=m(x)[0].square().mean()
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in m.parameters())
torch.cuda.synchronize()
assert alone(u)
t=time.monotonic()
mins=torch.distributions.Multinomial(30,torch.ones(10,device='cuda')).sample((64,14))
level=torch.rand(64,10,device='cuda')
for day in range(14):
    scale=mins[:,day]*60/170
    dose=(scale*level).clamp(max=2.073)
    for _ in range(16):
        dose=(scale*(level+.4*dose.pow(.3))).clamp(max=2.073)
    level=(level+.03*dose.sqrt())*.985
assert torch.isfinite(level).all()
torch.cuda.synchronize()
elapsed=time.monotonic()-t
dump(Path(sys.argv[1]),dict(device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
     memory=torch.cuda.get_device_properties(0).total_memory,peak=torch.cuda.max_memory_allocated(),
     forward_backward_seconds=t-start,candidate_days_per_second=64*14/elapsed,seconds=elapsed+t-start))
