"""Separate duration-proxy and history-only prediction regimes."""
from copy import copy
from collections import defaultdict
import numpy as np
import torch
from .data import split_rows,targets
from .rescore import masks,score,expand,check
from .analysis import forecast_intervals
from .grid import NEURAL

def donors(d):
    pool=defaultdict(list)
    for i in d.train:
        a=d.rows[i]
        prefix,n=split_rows(a)
        if not len(prefix):continue
        for horizon,idx in targets(a).items():
            for k in idx:
                pool[horizon,int(a[k,1])].append((int(i),int(k),n))
    return pool

def surrogate(d,i,entry):
    owner,k,n=entry
    a=d.rows[owner]
    original=split_rows(d.rows[i])[0]
    # Transfer the complete planned visit, including context-only exposure times.
    end=np.flatnonzero(a[:,2]==a[k,2])[-1]+1
    rows=a[n:end].copy()
    relative=rows[:,3]-a[n-1,3]
    rows[:,0]=i
    rows[:,3]=original[-1,3]+relative
    rows[:,12]=(original[-1,12]+np.floor(relative))%7
    rows[:,[4,5,7,9,10,11]]=0.
    x=np.vstack((original,rows))
    for j in range(20):
        idx=x[:,1]==j
        x[idx,9]=np.diff(x[idx,3],prepend=0.)
    return x,len(original)+k-n

def bind_features(c,m,d,ids,stage=None):
    from .native import Backbone
    from .adapter import Bank
    inference=Backbone(c,{17:'chronos',18:'qwen'}[m],d)
    histories={};histories[0,0,0]=[]
    for i in ids:
        a=split_rows(d.rows[i])[0]
        for j in range(20):
            y=a[(a[:,1]==j)&(a[:,8]>=0),5]
            for k in range(1,len(y)+1):histories[i,j,k]=y[max(0,k-16):k].tolist()
    bank=object.__new__(Bank)
    bank.index={key:i for i,key in enumerate(histories)}
    size=128 if m==18 else 512
    x=list(histories.values());v=[]
    if stage=='permute':x=[row[::-1] for row in x]
    for n in range(0,len(x),size):
        v.append(inference(x[n:n+size])[0])
        c.poll()
    bank.x=torch.cat(v).half().float()
    bank.x[0]=0.
    if stage=='remove':bank.x.zero_()
    c.s['prefix_calls']=inference.calls
    c.s['prefix_seconds']=inference.seconds
    return bank

def predictor(c,model,d,people,stage=None):
    m=model['id']
    if m in NEURAL:
        from .neural import net_for
        from .predict import predict
        if m in (17,18):d.bank=bind_features(c,m,d,people,stage)
        c.cuda()
        net=net_for(model,c.device)
        def generate(view,ids):
            view.prediction_frames={}
            if hasattr(view,'bank'):view.bank.idx={}
            return predict(net,view,ids)
    elif m in (12,13,14):
        from p3.v1.dynamics import predictions
        def generate(view,ids):return list(predictions(model,view,ids,draws=512))
    elif m in (2,3,11):
        from .statistical import forecast
        def generate(view,ids):return [v for i in ids for v in forecast(model,view,i)]
    else:raise ValueError('forecast type')
    return generate

def history_only(c,d,people,generate):
    pool=donors(d)
    labels=masks(d,people)
    records=c.s.setdefault('rows',[])
    selections=c.s.setdefault('training_schedules',[])
    for n,((i,h,k),r) in enumerate(labels.items()):
        if n<len(records):continue
        j=int(r[1]);options=pool[h,j]
        check(len(options)>0,'no training schedule support')
        # The draw key is independent of actual future times, activities and outcomes.
        rng=np.random.default_rng([9103,c.seed,i,h,j])
        ids=rng.integers(len(options),size=16)
        samples=[]
        for position in ids:
            donor=options[int(position)]
            view=copy(d)
            a,idx=surrogate(d,i,donor)
            view.rows={i:a}
            event=next(row for row in generate(view,[i]) if row[2]==idx)
            samples.append(event[5:7])
            c.poll()
        mu,sd=np.asarray(samples).T
        records.append([i,h,k,j,float(r[5]),float(mu.mean()),float(np.sqrt(mu.var()+np.mean(sd**2))),float(r[4]),float(r[9])])
        selections.append([options[int(v)] for v in ids])
        c.s.update(step=n+1,examples=16*(n+1))
        c.poll()
    return records

def summary(records,d):
    ans={}
    people=set(map(int,d.cases))
    common=people.copy()
    for h in (1,5,14,30):common&={r[0] for r in records if r[1]==h}
    for key,mask in [('test',set(d.test)),('A',people),('common',common)]:
        rows=[r for r in records if r[0] in mask]
        check(bool(rows),'empty mask '+key)
        ans[key]=dict(scores=score(rows),intervals=forecast_intervals(rows,d.fold),
            sizes={str(h):len({r[0] for r in rows if r[1]==h}) for h in (1,5,14,30)})
    return ans

def run(c,d,model,regime):
    people=d.test
    generate=predictor(c,model,d,people)
    if regime=='conditional':
        rows=c.s.setdefault('rows',[])
        for start in range(c.s.get('cursor',0),len(people),8):
            group=people[start:start+8]
            rows.extend(generate(d,group))
            c.s.update(cursor=start+len(group),examples=len(rows),step=start+len(group))
            c.poll()
        rows=expand(d,rows,people,legacy=True)
    elif regime=='history':rows=history_only(c,d,people,generate)
    else:raise ValueError('unknown forecast regime')
    c.s['rows']=rows
    c.finish(summary(rows,d))
