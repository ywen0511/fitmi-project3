"""Schedule only after the dual holdout lock. Persist complete weeks as recovery boundaries."""
import numpy as np
import torch
from p3 import protocol as pr
from .loop import Tracker,assess,generate,pack
from .planner import key,EQUAL
from .fixed import PLANS,engine
from .runtime import load
from .grid import CFG
from .rescore import check

def transform(twin,stage):
    if stage in ('remove','permute'):twin.ablation=stage
    if stage in ('swap','timing','rest'):
        values=twin.values
        def ablate(state,x,w):
            if stage=='swap':x=np.roll(x,1,axis=3)
            elif stage=='timing':x=x.reshape(len(x),64,-1,7,10)[:,:,:,::-1].copy().reshape(x.shape)
            else:x=np.zeros_like(x)
            return values(state,x,w)
        twin.values=ablate

def lift(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if isinstance(x,list):return [lift(a,device) for a in x]
    if isinstance(x,tuple):return tuple(lift(a,device) for a in x)
    return x

@torch.no_grad()
def full(c,world,twin,people,rep,stage,plan=None):
    from .mechanism import Mechanism
    seed=c.seed
    mode='frozen' if stage=='population' else stage
    tracker=Tracker(twin,people,k=0 if stage in ('population','cold') else 5,mode=mode)
    eps=np.stack([np.random.default_rng([5101,seed,i,rep]).standard_normal((183,2,10)) for i in people])
    state=c.s.setdefault('current',dict(people=people,rep=rep,stage=stage,logs=[],tests=[],packets=[],day=0,
                                   minutes=torch.zeros((len(people),182,10),dtype=torch.int64)))
    check((people,rep,stage)==(state['people'],state['rep'],state['stage']),'wrong checkpoint')
    if state['day']:
        hidden=lift(state['world'],world.device)
        if isinstance(twin,Mechanism):
            tracker.events=[[v.numpy() for v in seq] for seq in state['events']]
            tracker.state=[tuple(v.numpy() if torch.is_tensor(v) else v for v in row) for row in state['twin']]
        else:tracker.state=lift(state['twin'],getattr(twin,'device','cpu'))
    else:hidden=world.initial(people)
    minutes=state['minutes'].numpy()
    for day in range(state['day'],183):
        if day%14==0:
            hidden,packet=generate(world,hidden,np.full((len(people),10),.25),day,True,eps[:,day,0])
            state['tests'].append(pack(packet['private']))
            state['packets'].append(pack(packet))
            tracker.update(packet)
        if day==182:break
        if day<168 and day%7==0:
            w=day//7
            keys=[key(seed,i,rep,w) for i in people]
            if plan is None:action,rounds=tracker.decision(w,keys)
            else:action=np.broadcast_to(plan[day:day+7],(len(people),7,10));rounds=[]
            minutes[:,day:day+7]=action
            state['logs'].append(pack(dict(week=w,executed=action,rounds=rounds,keys=keys,
                                          twin=tracker.state,environment=hidden)))
        hidden,packet=generate(world,hidden,minutes[:,day],day,False,eps[:,day,1])
        tracker.update(packet)
        state['packets'].append(pack(packet))
        if day%7==6:
            state.update(day=day+1,world=pack(hidden),twin=pack(tracker.state),events=pack(tracker.events),
                         remaining=0,seed=seed)
            c.poll()
    for a in minutes:pr.validate(a,integral=True)
    check(len(state['logs'])==24 and len(state['tests'])==14,'trajectory length')
    tests=torch.stack(state['tests'],1)
    return dict(people=people,seed=seed,rep=rep,mode=mode,logs=state['logs'],minutes=state['minutes'],
        observations=state['packets'],tests=tests,scores=pack(assess(tests[:,0].numpy(),tests[:,-1].numpy())))

def run(c,d,twin,world,stage):
    transform(twin,stage)
    r=c.job['settings']
    check(stage in ('updated','frozen','shuffled','universal','state-only','population','cold',
                    'alternate','disjoint','remove','permute','swap','timing','rest'),'unhandled scheduling control')
    plan=None
    if stage=='universal':
        meta=load(f"f{r['fold']}-s1701-t0-feedback",True)
        plan=PLANS[meta['world_calibration']['primary']['universal']]
    chunks=np.array_split(d.cases,int(np.ceil(len(d.cases)/8)))
    tasks=[(list(map(int,group)),rep) for rep in range(8) for group in chunks]
    saved=c.s.setdefault('trajectories',[])
    for people,rep in tasks[len(saved):]:
        path=full(c,world,twin,people,rep,stage,plan)
        saved.append(path);del c.s['current']
        c.s.update(step=len(saved),examples=sum(len(t['people'])*24 for t in saved))
        c.poll(milestone=True)
    check(c.s['examples']==len(d.cases)*8*24,'coverage')
    c.finish(dict(people=len(d.cases),replicates=8,decisions=c.s['examples'],gain=float(torch.cat([t['scores']['gain'] for t in saved]).mean())))
