"""One joint public belief and one independently fitted private environment per rollout."""
import numpy as np
import torch
from p3 import protocol as pr
from .policy import decode,likelihood,accounting
from .belief import Joint

def streams(seed,people,replicate):
    keys=[[5101,int(seed),int(i),int(r)] for i,r in zip(people,replicate)]
    if len({tuple(k) for k in keys})!=len(people):raise ValueError('repeated trajectory key')
    return np.stack([np.random.default_rng(k).standard_normal((183,2,10)) for k in keys])

def public_event(world,hidden,a,day,test,z):
    _,level,sd,_=world.event(hidden,a,day,test)
    if test:y=(15*(level+world.sigma*z)).round().clamp_min(0)/15
    else:y=torch.where(a>0,(level+sd*z).clamp_min(0),0.)
    new=world.event(hidden,a,day,test,y)[0]
    return new,level,y

@torch.no_grad()
def rollout(net,world,private,d,bank,noise,mode,rng,fixed=None,record=False,poll=lambda:None):
    # Common collection and evaluation path. No decision receives the hidden state.
    public=Joint(d,bank)
    beta=world.beta
    h=None
    records=[];trace=[];tests=[];events=[]
    plans=[]
    b=len(noise)
    rest=noise.new_zeros(b,10)
    initial=None
    for day in range(183):
        if day%14==0:
            test=rest+.25
            private,level,y=public_event(world,private,test,day,True,noise[:,day,0])
            tests.append(level)
            public.assimilate(test,day,True,y)
            if record:events.append(y)
        if day==182:break
        if day%7==0 and day<168:
            w=day//7
            obs,ess=public.summary(w)
            if initial is None:initial=obs[:,:10]
            potential=((obs[:,:10]-initial).double()@beta).float()
            logits,v,h=net(obs[:,None],h)
            if mode=='random':logits=logits*0.
            if mode in ("equal","cem","greedy") and fixed is None:
                from .algorithms import decide
                a,t,rounds=decide(public,d,net.space,mode,w,rng,poll)
                plans.append(rounds)
            elif fixed is None:
                a,t=decode(logits,net.space,'sampled' if mode=='random' else mode,rng)
            else:a,t=fixed['actions'][:,w],fixed['tokens'][:,w]
            lp,ent=likelihood(logits,t,net.space)
            records.append((obs,t,a,v[:,0],lp,ent,potential,ess[:,0]))
            if record:trace.append((private,public.r,public.total,public.logmass,h))
            poll()
        m=a[:,day%7].to(rest.dtype) if day<168 else rest
        private,level,y=public_event(world,private,m,day,False,noise[:,day,1])
        public.assimilate(m,day,False,y)
        if record:events.append(y)
    tests=torch.stack(tests,1)
    changes=tests[:,1:].double()-tests[:,:-1].double()
    gains=changes@beta
    clock=world.beta.new_tensor([float(pr.score(np.zeros(10),52+2*k)) for k in range(14)])
    rewards=gains+torch.diff(clock)
    gain=(tests[:,-1].double()-tests[:,0].double())@beta+clock[-1]-clock[0]
    torch.testing.assert_close(gain,rewards.sum(1),rtol=1e-7,atol=1e-7)
    batch={name:torch.stack(r,1) for name,r in zip('public tokens actions predicted logp entropy potential ess'.split(),zip(*records))}
    batch.update(gain=gain.float(),tests=tests,rewards=rewards)
    if not all(torch.isfinite(v).all() for v in batch.values()):raise ValueError('nonfinite rollout')
    batch['accounting']=accounting(batch['actions'],batch['tokens'],net.space)
    if record:batch.update(trace=trace,plans=plans,events=torch.stack(events,1))
    return batch

def parity(net,world,private,d,bank,z,rng):
    a=rollout(net,world,private,d,bank,z,'sampled',rng,record=True)
    b=rollout(net,world,private,d,bank,z,'deterministic',rng,fixed=a,record=True)
    for k in ('events','actions','tokens','public','predicted','tests','gain','ess','rewards','logp'):
        torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
    for j,(r,s) in enumerate(zip(a['trace'],b['trace'])):
        for x,y in zip(r,s):
            if x is not None:torch.testing.assert_close(x,y,rtol=0,atol=0)
    return a
