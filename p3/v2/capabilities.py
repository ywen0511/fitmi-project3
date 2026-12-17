"""Separate paired intervention, curve and control calculations."""
import numpy as np
import torch
from scipy.stats import rankdata
from .fixed import PLANS,simulate,analyse,mechanism_paths,compare
from .mechanism import Mechanism
from .data import split_rows
from .loop import pack
from .rescore import check
from p3 import protocol as pr
from p3.v1.dynamics import event

@torch.no_grad()
def curves(twin,person):
    doses=[(x,1) for x in [0,1,3,6]]+[(3,x) for x in [1,7,14,30]]
    if isinstance(twin,Mechanism):
        b,u,t,*_=twin.update(person,[])
        values=[]
        for j in range(10):
            vec=[]
            for m,g in doses:
                y=[]
                for k in (0,m):
                    r=b[j].copy()
                    extra=event(r,k*60.,0.,u,t,twin.d.mean,twin.d.sd)[3]
                    y.append(event(r,0.,float(g),u+extra,t+g,twin.d.mean,twin.d.sd)[0])
                vec.append(y[1]-y[0])
            values.append(vec)
        return np.array(values)
    state=twin.initial([person])
    actions=np.vstack([np.zeros((1,10)),np.eye(10),3*np.eye(10),6*np.eye(10)])
    state=tuple(q.repeat_interleave(len(actions),dim=0) for q in state)
    state=twin.event(state,twin.f(actions),0)[0]
    rest=twin.f(np.zeros_like(actions))
    out={}
    for day in range(1,31):
        if day in (1,7,14,30):
            out[day]=twin.event(state,rest+.25,day,True)[1].cpu().numpy()
        state=twin.event(state,rest,day)[0]
    return np.array([[out[g][0 if m==0 else 1+10*[1,3,6].index(m)+j,j]-out[g][0,j]
                      for m,g in doses] for j in range(10)])

def curve_metrics(a,b):
    check(a.shape==b.shape==(10,8) and np.isfinite(a+b).all(),'invalid curve')
    mask=abs(b)>1e-4
    mask[:,0]=False
    # Columns 2 and 4 are the same three-minute one-day comparison.
    mask[:,4]=False
    return dict(directions=int(mask.sum()),correct=int(((np.sign(a)==np.sign(b))&mask).sum()),
        magnitude=float(abs(abs(a[:,1:4])-abs(b[:,1:4])).mean()),
        curve=float(np.sqrt(np.mean((a[:,1:4]-b[:,1:4])**2))),
        recovery=float(abs((a[:,5:]-a[:,4:5])-(b[:,5:]-b[:,4:5])).mean()))

def plan_metrics(a,b,universal,shuffle):
    check(a.shape==b.shape==(16,48) and np.isfinite(a+b).all(),'plan response')
    x,y=a.mean(0),b.mean(0)
    top=int(x.argmax())
    xr,yr=rankdata(x),rankdata(y)
    valid=float(np.ptp(x))>1e-7 and float(np.ptp(y))>1e-7
    return dict(contrast=compare(x,y),chosen=top,winner=int(y.argmax()),ties=int((y.max()-y<=1e-7).sum()),
        predicted_ties=int((x.max()-x<=1e-7).sum()),regret=float(y.max()-y[top]),
        universal_regret=float(y.max()-y[universal]),shuffled_regret=float(y.max()-y[shuffle]),
        rank=float(np.corrcoef(xr,yr)[0,1]) if valid else None,
        paired_sd=float((b[:,1:]-b[:,:1]).std(0).mean()),unpaired_sd=float((b[:,1:]-np.roll(b[:,:1],1,0)).std(0).mean()))

def paths(c,twin,model,d,i,stream,plans=PLANS,n=16):
    if isinstance(twin,Mechanism):
        return mechanism_paths(model,d,i,c.seed,plans,n)
    return simulate(twin,i,c.seed,plans,n,stream,c.poll,chunk=4 if model['id'] in (6,7,9,15,16) else 48,
                    recovery=c.s.setdefault('boundary',{}))

def explain(c,d,twin,world):
    rows=c.s.setdefault('records',[])
    for i in d.cases[len(rows):]:
        a,b=curves(twin,int(i)),curves(world,int(i))
        rows.append(pack(dict(person=i,twin=a,world=b,metrics=curve_metrics(a,b))))
        c.s.update(step=len(rows),examples=len(rows)*80)
        c.poll(milestone=True)
    den=sum(r['metrics']['directions'] for r in rows)
    check(den>0,'no nonzero contrasts')
    c.finish(dict(direction=sum(r['metrics']['correct'] for r in rows)/den,eligible=den,
                  **{k:float(np.mean([r['metrics'][k] for r in rows])) for k in ('curve','magnitude','recovery')}))

def intervenability(c,d,e,twin,world,m,w,universal):
    records=c.s.setdefault('records',[])
    for i in d.cases[len(records):]:
        if 'predictions' not in c.s:
            c.s['predictions']=pack(paths(c,twin,m,d,int(i),1))
            c.poll(milestone=True)
        actual=paths(c,world,w,e,int(i),2)
        pred=c.s.pop('predictions')
        records.append(pack(dict(person=i,pred=pred,world=actual,scores=analyse(pred.numpy()),reference=analyse(actual))))
        c.s.update(step=len(records),examples=len(records)*16*48*2)
        c.poll(milestone=True)
    shuffled=np.roll([int(r['scores'].numpy().mean(0).argmax()) for r in records],
                     np.random.default_rng([9101,c.seed]).integers(1,len(records)))
    for r,k in zip(records,shuffled):
        r['metrics']=plan_metrics(r['scores'].numpy(),r['reference'].numpy(),universal,int(k))
    opt=np.bincount([r['metrics']['winner'] for r in records],minlength=48)
    c.finish(dict(patients=len(records),plans=48,replicates=16,winners=opt.tolist(),universal=universal,
                  modal=float(opt.max()/len(records)),**{k:float(np.mean([r['metrics'][k] for r in records]))
                  for k in ('regret','universal_regret','shuffled_regret','contrast')}))
