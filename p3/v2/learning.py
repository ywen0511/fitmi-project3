"""Prefix learning curves. No row after the cut enters a prefix estimator."""
import time
from copy import copy
import numpy as np
import torch
from .data import targets,split_rows
from .fixed import PLANS,analyse
from .loop import pack
from .mechanism import Mechanism
from .statloop import Statistical
from .recurrent import Recurrent
from .rescore import check
from p3 import protocol as pr
from p3.study import history
from .posterior import condition
from p3.v1.dynamics import future

def view(twin,i,a):
    other=copy(twin)
    d=copy(twin.d)
    d.rows={i:a}
    other.d=d
    return other

def prefix(twin,i,axis,n,mode):
    d=twin.d
    a=split_rows(d.rows[i],axis,n)[0]
    if mode=='frozen':
        # Keep elapsed time and exposure, withhold all responses.
        a=a.copy()
        a[:,8]=-1
    return view(twin,i,a)

def posterior(twin,i,mode):
    d=twin.d;a=d.rows[i]
    p,_,_=condition(twin.model,d,a if mode=='updated' else a[:0])
    _,state,total,t=history(a,p,len(a),d.mean,d.sd,mode!='frozen')
    return np.pad(state,((0,0),(0,12))),total,t

@torch.no_grad()
def next_visit(twin,i,mode,visit):
    d=twin.d
    a=d.rows[i]
    t=float(a[-1,3]) if len(a) else 0.
    if isinstance(twin,Mechanism):
        r,u,t=posterior(twin,i,mode)
        return future(r,u,t,visit,d.mean,d.sd)[:,0]
    out=[]
    for row in visit:
        j=int(row[1])
        z=copy(twin);z.d=copy(d)
        z.d.ids=np.array([j]+[int(k) for k in d.ids if k!=j][:9])
        if isinstance(z,Statistical):
            z=Statistical(twin.m,z.d)
        else:
            z.ids=torch.as_tensor(z.d.ids,device=z.device)
            z.scale=z.f(d.scale[z.d.ids])
        state=z.initial([i],axis='observations',k=10**9)
        if not isinstance(z,Statistical):
            idx=-2 if hasattr(z,"fresh") else -1
            state=list(state);state[idx]=state[idx]+row[3]-t;state=tuple(state)
        minutes=z.f(np.array([[row[6]/60]+[0.]*9]))
        out.append(float(z.event(state,minutes,row[3]-t)[1][0,0]))
    return np.array(out)

def fixed_values(twin,i,mode):
    if isinstance(twin,Mechanism):
        b,u,t=posterior(twin,i,mode)
        from p3.v1.dynamics import rollout
        levels=np.stack([rollout(b[twin.d.ids].copy(),u,t,x,twin.d.mean,twin.d.sd,np.zeros((183,10)))[0] for x in PLANS])
        return pr.score(levels[:,-1],78)-pr.score(levels[:,0],52)
    a=twin.initial([i],axis='observations',k=10**9)
    a,y,*_=twin.event(a,twin.f(np.full((1,10),.25)),0,True)
    return twin.values(a,PLANS[None],0)[0]-pr.score(y.cpu().numpy()[0],52)

@torch.no_grad()
def run(c,d,e,twin,world):
    tasks=[]
    for i in d.cases:
        for axis,cuts in [('observations',[0,5,10,20]),('weeks',[0,2,4,8])]:
            for cut in cuts:tasks.append((int(i),axis,cut))
    rows=c.s.setdefault('records',[])
    for i,axis,n in tasks[len(rows):]:
        indices=targets(d.rows[i],axis,n).get(1)
        entry=dict(person=i,axis=axis,limit=n)
        if indices is None:
            rows.append(dict(entry,eligible=False,reason='no subsequent eligible complete visit'))
            c.poll()
            continue
        a=d.rows[i];visit=a[indices]
        env=prefix(world,i,axis,n,'updated')
        actual=fixed_values(env,i,'updated')
        entry.update(eligible=True,indices=indices.tolist(),target=visit[:,5].tolist(),reference=actual)
        for mode in ('frozen','state-only','updated'):
            start=time.monotonic()
            z=prefix(twin,i,axis,n,mode)
            forecast=next_visit(z,i,mode,visit)
            plans=fixed_values(z,i,mode)
            chosen=int(plans.argmax())
            check(np.isfinite(plans).all() and np.isfinite(forecast).all(),'unstable prefix')
            entry[mode]=dict(prediction=forecast,plans=plans,gain=float(actual[chosen]),regret=float(actual.max()-actual[chosen]),
                mse=float(np.mean((forecast-visit[:,5])**2)),seconds=time.monotonic()-start)
        # Reconstruct all intermediate public prefixes, using no subsequent visit.
        measured=split_rows(a,axis,n)[0]
        series=[]
        for stop in np.flatnonzero(np.r_[np.diff(measured[:,2])!=0,True])+1 if len(measured) else []:
            piece=view(twin,i,measured[:stop])
            if isinstance(twin,Mechanism):
                state=piece.update(i,[],k=int(measured[stop-1,2]))
                series.append(pack(state[3]))
            else:series.append(pack(piece.initial([i],axis='observations',k=10**9)[0]))
        entry['prefix_states']=series
        rows.append(pack(entry))
        c.s.update(step=len(rows),examples=sum(len(r.get('indices',[])) for r in rows))
        c.poll(milestone=True)
    c.finish(dict(prefixes=len(rows),eligible=sum(r['eligible'] for r in rows)))
