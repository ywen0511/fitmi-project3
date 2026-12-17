"""V1 validation audit only. Couple exogenous randomness across decoding modes."""
import torch,numpy as np,time
from p3.v1 import ppo
from .audit import old,allocation
from p3.v1.data import Cohort


def run(c):
    d,e=Cohort(),Cohort('environment')
    start=time.perf_counter()
    x=ppo.cohort(d,e,old('environment')['model'],old('fit-p4c-1701')['model'],True)
    policies={f'{p}-{m}-{seed}':old(f'train-{p}-{m}-{seed}')['policy'] for p in ('policy','library') for m in ('ppo','rppo') for seed in (1701,1702,1703)}
    c.s['preprocessing']=time.perf_counter()-start
    c.cuda()
    x=x.cuda()
    mean,sd=[torch.tensor(y,dtype=torch.float32,device='cuda') for y in (d.mean,d.sd)]
    original=ppo.choose
    rows=c.s.setdefault('rows',[])
    for j,(key,policy) in enumerate(policies.items()):
        for mode in ['sample','mode']:
            if len(rows)>2*j+int(mode=='mode'):continue
            net=ppo.Policy(policy['recurrent'],policy['restricted']).float().cuda()
            net.load_state_dict(policy['weights'])
            net.eval()
            acts=[]
            stops=[]
            torch.cuda.manual_seed(5101)
            def choose(logits,restricted,unused):
                with torch.random.fork_rng(devices=[0]):
                    torch.cuda.manual_seed(4101+len(acts))
                    a,tok=original(logits,restricted,mode)
                acts.append(a)
                if not restricted:stops.append((tok==61).any(1))
                return a,tok
            try:
                ppo.choose=choose
                _,_,_,_,gain=ppo.rollout(net,x,len(x),mean,sd,'mode')
            finally:ppo.choose=original
            a=torch.stack(acts,1).cpu()
            assert a.shape==(199,24,7,10)
            rows.append(dict(key=key,mode=mode,allocation=allocation(a.numpy()),gain=float(gain.mean()),
                    stop=float(torch.stack(stops).float().mean()) if stops else None))
            c.s.setdefault('actions',[]).append(a)
            c.s.setdefault('gains',[]).append(gain.cpu())
            c.s.update(step=len(rows),examples=len(rows)*199*24,lineage='V1 restored policy validation diagnosis only')
            c.poll(milestone=True)
    c.finish(dict(comparisons=len(rows)//2,patients=len(x)))
