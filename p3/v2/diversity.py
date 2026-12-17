"""Reproducible nested sources of predictive variation, reported separately."""
import numpy as np
import torch
from .fixed import PLANS
from .mechanism import Mechanism
from .loop import pack
from .rescore import check
from .data import split_rows
from p3 import protocol as pr

def variation(d):
    # Method-of-moments variance partition estimated without evaluation histories.
    f=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
    rates=f.groupby(['task','person']).rate.agg(['mean','var','count'])
    ratios=[]
    for j in d.ids:
        z=rates.loc[j].dropna()
        within=float(z['var'].mean())
        between=max(0.,float(z['mean'].var()-(z['var']/z['count']).mean()))
        ratios.append(between/max(1e-12,within+between))
    return np.array(ratios)

def mechanistic(model,d,i,plans,seed,stream,process):
    from .posterior import condition,perturb
    from p3.v1.dynamics import rollout
    from p3.study import history
    a=split_rows(d.rows[i])[0]
    p,_,sd=condition(model,d,a)
    out=[]
    for rep in range(128):
        rng=np.random.default_rng([seed,i,stream,rep])
        q=perturb(model,p,sd,rng)
        _,r,total,t=history(a,q,len(a),d.mean,d.sd)
        noise=rng.standard_normal((183,10))*process
        r=np.pad(r[d.ids],((0,0),(0,12)))
        out.append([rollout(r.copy(),total,t,x,d.mean,d.sd,noise)[0] for x in plans])
    return np.stack(out)

@torch.no_grad()
def learned(twin,d,i,plans,seed,stream,process,eta,poll,recovery):
    # Persistent patient-task random intercept in predictive SD units. Independent
    # event innovations are fed into each model's actual history update.
    latent=twin.initial([i])
    n=128*len(plans)
    current=tuple(v.repeat_interleave(n,dim=0) for v in latent)
    rng=np.random.default_rng([seed,i,stream])
    noise=twin.f(rng.standard_normal((128,183,2,10))).repeat_interleave(len(plans),0)
    fixed=twin.f(rng.standard_normal((128,10))).repeat_interleave(len(plans),0)*twin.f(np.sqrt(eta))
    event=twin.f(np.sqrt(1-eta))
    actions=twin.f(np.tile(plans,(128,1,1)))
    result=[]
    if recovery:
        check(recovery['key']==[i,seed,stream,process],'different diversity stream')
        current=tuple(v.to(actions.device) for v in recovery['state'])
        result=[v.to(actions.device) for v in recovery['tests']]
    for day in range(recovery.get('day',0),183):
        for test in ([True] if day%14==0 else [])+([False] if day<182 else []):
            a=torch.full_like(actions[:,0],.25) if test else actions[:,day]
            _,mu,sd,_=twin.event(current,a,day,test)
            level=mu+sd*fixed
            if test:
                result.append(level)
                y=(15*(level+twin.f(pr.NOISE)*noise[:,day,0]*process)).round().clamp_min(0)/15
            else:y=torch.where(a>0,(level+sd*noise[:,day,1]*event*process).clamp_min(0),0.)
            current=twin.event(current,a,day,test,y)[0]
        recovery.update(key=[i,seed,stream,process],day=day+1,state=current,tests=result)
        poll()
    recovery.clear()
    return torch.stack(result,1).reshape(128,len(plans),14,10).cpu().numpy()

def paths(c,twin,model,d,i,stream,name):
    plans=PLANS[[0,1,32]]
    if isinstance(twin,Mechanism):
        def make(process):return mechanistic(model,d,i,plans,c.seed,stream,process)
    else:
        if not hasattr(d,'eta'):d.eta=variation(d)
        def make(process):return learned(twin,d,i,plans,c.seed,stream,process,d.eta,c.poll,c.s.setdefault('path_boundary',{}))
    draws=c.s.setdefault('pending',{}).setdefault(name,{})
    for key in ('persistent','process'):
        if key not in draws:
            draws[key]=pack(make(key=='process'))
            c.poll(milestone=True)
    x=draws['process'].numpy()
    check(x.shape==(128,3,14,10) and np.isfinite(x).all(),'diversity paths')
    z=np.random.default_rng([c.seed,i,stream,3]).standard_normal((128,1,14,10))
    y=np.maximum(0,np.rint((x+z*pr.NOISE)*15))/15
    draws['measured']=pack(y)
    return draws

def statistics(a,b):
    check(a.shape==b.shape==(128,3,14,10),'diversity shape')
    check(np.isfinite(a).all() and np.isfinite(b).all(),'nonfinite path')
    ordered=np.sort(a,axis=0)
    n=len(a)
    gini=((2*np.arange(n)+1-n)[:,None,None,None]*ordered).sum(0)/n**2
    crps=np.zeros_like(gini)
    for y in b:crps+=abs(a-y).mean(0)/n
    crps-=gini
    out=dict(crps=crps.mean((1,2)).tolist(),terminal=a[:,:,-1].std(0).mean(1).tolist())
    for q in (.9,.95):
        low,high=np.quantile(a,[(1-q)/2,(1+q)/2],axis=0)
        out['coverage'+str(q)]=((b>=low)&(b<=high)).mean((0,2,3)).tolist()
        out['width'+str(q)]=(high-low).mean((1,2)).tolist()
    x=a-a.mean(0)
    num=(x[:,:,:-1]*x[:,:,1:]).sum((0,2,3))
    den=np.sqrt((x[:,:,:-1]**2).sum((0,2,3))*(x[:,:,1:]**2).sum((0,2,3)))
    out['serial']=[float(u/v) if v>0 else None for u,v in zip(num,den)]
    return out

def run(c,d,e,twin,world,m,w):
    results=c.s.setdefault('records',[])
    for person in d.cases[len(results):]:
        i=int(person)
        p=paths(c,twin,m,d,i,1,'twin')
        q=paths(c,world,w,e,i,2,'world')
        diagnostic={k:statistics(p[k].numpy(),q[k].numpy()) for k in p}
        results.append(dict(person=i,twin=p,world=q,simulated=diagnostic))
        del c.s['pending']
        c.s.update(examples=len(results)*128*3*2,step=len(results))
        c.poll(milestone=True)
    c.finish(dict(people=len(results),plans=[0,1,32],draws=128,
                  simulated_crps=float(np.mean([v['simulated']['measured']['crps'] for v in results]))))
