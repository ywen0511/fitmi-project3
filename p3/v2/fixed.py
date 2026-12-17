"""Static-plan sensitivity and blinded production probes. No final test data."""
import time,json
import torch
import numpy as np
from .grid import DIR,CFG,sha
from .data import Cohort,split_rows
from .runtime import load
from .loop import pack
from .recurrent import Recurrent
from .mechanism import Mechanism
from .statloop import Statistical
from .milestone import probes
from .statistical import population
from p3 import protocol as pr

PLANS=np.asarray(json.loads((DIR/'plans.json').read_text()),float)
for plan in PLANS:pr.validate(plan,integral=True)
assert PLANS.shape==(48,182,10)

def simulated_truth(d,i):
    a=split_rows(d.rows[i])[0]
    a=a[a[:,8]>=0]
    pop=population(d)[d.ids]
    scale=np.array([(a[a[:,1]==j,5].sum()+5*mu)/((5+(a[:,1]==j).sum())*mu) for j,mu in zip(d.ids,pop)])
    delta=.01*(PLANS**.5*np.exp((np.arange(182)-182)/60)[None,:,None]).sum(1)*scale
    return pr.retained_gain(delta)

def mechanism_paths(model,d,i,seed,plans=PLANS,n=16):
    from .posterior import condition,perturb
    from p3.study import history
    from p3.v1.dynamics import rollout
    a=split_rows(d.rows[i])[0]
    p,_,sd=condition(model,d,a)
    tests=[]
    for rep in range(n):
        q=perturb(model,p,sd,np.random.default_rng([seed,i,rep,0]))
        _,r,total,t=history(a,q,len(a),d.mean,d.sd)
        u=np.pad(r[d.ids],((0,0),(0,12)))
        z=np.random.default_rng([seed,i,rep,1]).standard_normal((183,10))
        tests.append([rollout(u.copy(),total,t,x,d.mean,d.sd,z)[0] for x in plans])
    return np.array(tests)

@torch.no_grad()
def simulate(twin,i,seed,plans=PLANS,n=16,stream=1,poll=lambda:None,chunk=48,recovery=None):
    state=twin.initial([i])
    eps=np.stack([np.random.default_rng([seed,i,r,stream]).standard_normal((183,2,10)) for r in range(n)])
    if recovery is None:recovery={}
    if recovery:assert recovery['id']==[i,seed,stream,chunk,n]
    recovery['id']=[i,seed,stream,chunk,n]
    blocks=[x.numpy() for x in recovery.get('completed',[])]
    for first in range(len(blocks)*chunk,len(plans),chunk):
        x=plans[first:first+chunk]
        size=n*len(x)
        current=tuple(q.repeat_interleave(size,0) for q in state)
        tests=[]
        actions=twin.f(np.tile(x,(n,1,1)))
        noise=twin.f(eps).repeat_interleave(len(x),0)
        test_noise=twin.f(pr.NOISE)
        if 'state' in recovery:
            current=tuple(x.to(actions.device) for x in recovery['state'])
            tests=[x.to(actions.device) for x in recovery['tests']]
        for day in range(recovery.get('next_day',0),183):
            for test in ([True] if day%14==0 else [])+([False] if day<182 else []):
                a=torch.full_like(actions[:,0],.25) if test else actions[:,day]
                _,mu,sd,_=twin.event(current,a,day,test)
                if test:
                    tests.append(mu)
                    y=(15*(mu+test_noise*noise[:,day,0])).round().clamp_min(0)/15
                else:y=torch.where(a>0,(mu+sd*noise[:,day,1]).clamp_min(0),0.)
                current=twin.event(current,a,day,test,y)[0]
            if day%14==0 or hasattr(twin,'stats'):
                recovery.update(next_day=day+1,state=current,tests=tests)
                poll()
        blocks.append(torch.stack(tests,1).reshape(n,len(x),14,10).cpu().numpy())
        for k in ('state','tests','next_day'):recovery.pop(k,None)
        recovery.setdefault('completed',[]).append(torch.from_numpy(blocks[-1]))
    recovery.clear()
    return np.concatenate(blocks,1)

def analyse(tests):
    if tests.shape!=(16,48,14,10) or not np.isfinite(tests).all():raise ValueError('missing paths')
    return pr.score(tests[:,:,-1],78)-pr.score(tests[:,:,0],52)

def compare(model,truth):
    diff=model-truth
    left,right=np.triu_indices(48,1)
    return float(abs(diff[left]-diff[right]).mean())

def engine(c,d,m,model):
    if m in (2,3,11):return Statistical(model,d)
    if m in (12,13,14):return Mechanism(model,d)
    if m in (17,18):
        from .online import Foundation
        return Foundation(c,model,d)
    c.cuda()
    return Recurrent(model,d,c.device)

def run(c):
    m=c.job['model']
    key='refit-'+str(m)
    model=load(key,True)['model']
    d=Cohort('panel')
    assert model['preproc']==d.preproc
    s=c.s
    if m==18 and "partitions" not in s:
        from .partitions import merge
        merge(c,d)
    if m==4:
        e=Cohort('devworld')
        other=Cohort('development')
        for i in np.r_[other.train,d.val]:
            a=d.rows[i].copy()
            a[:,4]*=d.scale[a[:,1].astype(int)]/e.scale[a[:,1].astype(int)]
            totals=np.bincount(a[:,2].astype(int),weights=a[:,4])
            a[:,7]=np.r_[0,np.cumsum(totals)][a[:,2].astype(int)]
            e.rows[i]=a
        world_model=load('development-4',True)['model']
    twin=engine(c,d,m,model)
    jobs=[('plans',twin,d.val,1)]
    if m==4:
        world=Recurrent(world_model,e,c.device)
        jobs.append(('world',world,np.r_[other.train,d.val],2))
    for label,t,people,stream in jobs:
        saved=s.setdefault(label,[])
        for person in people[len(saved):]:
            i=int(person)
            if isinstance(t,Mechanism):a=mechanism_paths(model,d,i,5101)
            else:a=simulate(t,i,5101,stream=stream,poll=c.poll,recovery=s.setdefault('boundary',{}),chunk=4 if m in (6,7,9,15,16) else 48)
            scores=analyse(a)
            saved.append(pack(dict(person=i,paths=a,scores=scores,known=simulated_truth(d,i),peak=float(abs(a).max()))))
            s.update(step=s.get('step',0)+1,examples=s.get('examples',0)+16*48)
            c.poll(milestone=len(saved)%10==0)
        c.poll(milestone=True)
    stable=max(v['peak'] for v in s['plans'])<=CFG['probes']['max_absolute_rate']
    if stable:
        feedback=probes(twin,d,key,s,c.poll)
    else:feedback=dict(passed=False,reason='unstable paths')
    error=[compare(v['scores'].numpy().mean(0),v['known'].numpy()) for v in s['plans']]
    c.finish(dict(stable=stable,feedback=feedback,mae=float(np.mean(error)),plans=48,reps=16,patients=len(d.val),seconds=c.elapsed()))
