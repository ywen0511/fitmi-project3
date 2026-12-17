"""A development-only integration check. No policy result or holdout score."""
from p3.v2.collect import *
from p3.v2.policy import Actor,improve
from p3.v2.belief import particles
from p3.v2.data import Cohort
from p3.v2.recurrent import Recurrent
from p3.v2.runtime import load
from p3.v2.verify import path_score,close
from p3.v2.loop import generate,assess
torch.set_num_threads(2)
torch.manual_seed(1701)
d=Cohort('development');e=Cohort('devworld')
model=load('development-14',True)['model']
world=Recurrent(load('development-4',True)['model'],e,'cpu')
ids=d.val[[0,-1]]
private=world.initial(ids)
r,u,t=zip(*(particles(model,d,i,1701) for i in ids))
bank=torch.stack(r),torch.tensor(u,dtype=torch.float64),torch.tensor(t,dtype=torch.float64)
rng=torch.Generator().manual_seed(4101)
noise=streams(1701,ids,[0,7])
for space in ['free','library','matched']:
    net=Actor(False,space)
    for method in ['equal','random','greedy','cem']:
        batch=rollout(net,world,private,d,bank,world.f(noise),method,rng,record=True)
        replay=rollout(net,world,private,d,bank,world.f(noise),'deterministic',rng,fixed=batch)
        torch.testing.assert_close(batch['gain'],replay['gain'],rtol=0.,atol=0.)
        print(space,method,'24 choices passed',flush=True)
