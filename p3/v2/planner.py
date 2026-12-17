"""Common weekly planner. Evaluator state is never an argument to search."""
import hashlib,json
import numpy as np
from p3.protocol import fixed,validate,score
from p3.v1.schedule import sample

EQUAL=fixed('P2')
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def key(seed,person,rep,week):return [4101,int(seed),int(person),int(rep),int(week)]


def candidates(keys,week,previous=None,provided=None):
    horizon=min(2,24-week)
    random=np.stack([np.random.default_rng([*k,int(previous is not None)]).random((64,horizon,70)) for k in keys])
    base=np.broadcast_to(np.r_[np.exp(-np.arange(61)/3.2),.003],(horizon,70,62)).copy()
    plans=[]
    for i,u in enumerate(random):
        prob=base
        if previous is not None:
            x,v=previous
            elite=x[i,np.argsort(-v[i],kind='stable')[:8]]
            counts=np.eye(62)[elite.astype(int).reshape(8,horizon,70)].sum(0)
            prob=.2*base+.8*counts
        block=sample(u,prob).reshape(64,horizon*7,10)
        block[0]=EQUAL[:horizon*7]
        plans.append(block)
    a=np.stack(plans)
    assert np.isfinite(a).all() and (a>=0).all() and np.equal(a,np.floor(a)).all()
    assert a.sum(3).max()<=60 and a.reshape(len(a),64,horizon,70).sum(3).max()<=180
    return a


def search(twin,belief,keys,week,first=None):
    assert 0<=week<24
    old=None;logs=[]
    for round_id in range(2):
        x=first if first is not None and round_id==0 else candidates(keys,week,old)
        values=twin.values(belief,x,week)
        if values.shape!=(len(keys),64) or not np.isfinite(values).all():raise ValueError('invalid plan values')
        winners=np.argmax(values>=values.max(1,keepdims=True)-1e-7,axis=1)
        indices=np.arange(len(keys))
        logs.append(dict(values=values,plans=x,choice=winners,actions=x[indices,winners,:7]))
        old=x,values
    combined=np.concatenate([r['values'] for r in logs],axis=1)
    chosen=np.argmax(combined>=combined.max(1,keepdims=True)-1e-7,axis=1)
    result=np.concatenate([r['plans'] for r in logs],axis=1)[indices,chosen,:7]
    return result,logs


class Fixture:
    """Analytic two-task utility. Same sampler, masks and complete CEM path."""
    def __init__(self,mode):self.mode=mode
    def assimilate(self,prior,response,update=True):
        return response if update else prior
    def values(self,belief,plans,week):
        diff=plans[:,:,:7,0].sum(2)-plans[:,:,:7,1].sum(2)
        if self.mode=='positive':return diff*belief
        if self.mode=='shortcut':return diff+belief
        if self.mode=='null':return 0.*diff
        raise ValueError(self.mode)


def fixtures():
    cases={}
    for mode in ('positive','null','shortcut'):
        obj=Fixture(mode);keys=[key(1701,0,0,2)]
        first=candidates(keys,2)
        actions=[];v=[]
        for y in (-1.,1.):
            a,rounds=search(obj,obj.assimilate(0.,y),keys,2,first)
            actions.append(a)
            v.append(rounds[0]['values'])
        flag=bool(np.ptp(v[1]-v[0])>1e-5)
        if mode=='positive':
            assert flag and actions[0][:,:,1].sum()>actions[0][:,:,0].sum() and actions[1][:,:,0].sum()>actions[1][:,:,1].sum()
        else:assert not flag and np.array_equal(*actions)
        cases[mode]=dict(span=float(np.ptp(v[1]-v[0])),responsive=flag)
    return cases
