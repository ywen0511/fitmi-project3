"""The planner sees only public events. Private innovations are keyed by calendar day."""
import numpy as np
import torch
from p3 import protocol as pr
from .mechanism import Mechanism
from .planner import EQUAL,search,key

def pack(x):
    if isinstance(x,np.ndarray):return torch.from_numpy(x.copy())
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,(tuple,list)):return type(x)(pack(v) for v in x)
    if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
    if isinstance(x,np.generic):return x.item()
    return x

def public(packet):
    return packet['minutes'],packet['day'],packet['test'],packet['response']

class Tracker:
    def __init__(self,twin,people,k=5,mode='updated'):
        self.twin=twin
        self.people=people
        self.mode=mode
        self.k=k
        self.events=[[] for _ in people]
        self.mech=isinstance(twin,Mechanism)
        if self.mech:self.state=[twin.update(i,[],k=k) for i in people]
        else:self.state=twin.initial(people,k=k)
    def update(self,packet,withhold=False):
        a,day,test,y=public(packet)
        if withhold or self.mode=='frozen':y=None
        elif self.mode=='shuffled':y=np.roll(y,1,axis=0)
        if self.mech:
            for j,record in enumerate(self.events):
                record.append(np.r_[day,int(test),a[j],np.full(10,np.nan) if y is None else y[j]])
        else:
            f=self.twin.f
            self.state=self.twin.event(self.state,f(a),day,test,None if y is None else f(y))[0]
    def decision(self,week,keys,first=None):
        if self.mech:
            self.state=[self.twin.update(i,h,k=self.k,initial=b[3],state_only=self.mode in ('state-only','frozen'))
                        for i,h,b in zip(self.people,self.events,self.state)]
        return search(self.twin,self.state,keys,week,first)

def generate(world,state,a,day,test,noise):
    minutes=world.f(a)
    _,mu,sd,_=world.event(state,minutes,day,test)
    level=mu.cpu().numpy()
    if test:y=np.maximum(0,np.rint(15*(level+pr.NOISE*noise))/15)
    else:y=np.where(a>0,np.maximum(0,level+sd.cpu().numpy()*noise),0)
    if not np.isfinite(y).all() or np.abs(level).max()>100:raise ValueError('unstable environment')
    state=world.event(state,minutes,day,test,world.f(y))[0]
    return state,dict(day=day,test=test,minutes=a,response=y,private=level)

def assess(start,end):
    return dict(gain=pr.score(end,78)-pr.score(start,52),task=pr.retained_gain(end-start),
                S1=pr.retained_gain(end-start,'S1'),S2=pr.retained_gain(end-start,'S2'))

@torch.no_grad()
def trajectory(world,twin,people,seed=1701,rep=0,mode='updated',checkpoint=None):
    hidden=world.initial(people)
    tracker=Tracker(twin,people,mode=mode)
    eps=np.stack([np.random.default_rng([5101,seed,i,rep]).standard_normal((183,2,10)) for i in people])
    minutes=np.zeros((len(people),182,10))
    obs=[];tests=[];logs=[]
    for day in range(183):
        if day%14==0:
            hidden,packet=generate(world,hidden,np.full((len(people),10),.25),day,True,eps[:,day,0])
            tests.append(packet['private']);obs.append(packet)
            tracker.update(packet)
        if day==182:break
        if day<168 and day%7==0:
            w=day//7
            keys=[key(seed,i,rep,w) for i in people]
            action,rounds=tracker.decision(w,keys)
            minutes[:,day:day+7]=action
            logs.append(dict(week=w,executed=action,rounds=rounds,twin=tracker.state,environment=hidden,keys=keys))
        hidden,packet=generate(world,hidden,minutes[:,day],day,False,eps[:,day,1])
        tracker.update(packet)
        obs.append(packet)
        if checkpoint and day%7==6:checkpoint()
    for a in minutes:pr.validate(a,integral=True)
    assert len(logs)==24 and len(tests)==14
    return pack(dict(people=people,seed=seed,rep=rep,mode=mode,logs=logs,minutes=minutes,observations=obs,
                     tests=np.stack(tests,1),scores=assess(tests[0],tests[-1])))
