"""Fold-local evaluation. Selection and paired commitment are enforced before entry."""
from copy import copy
import numpy as np
import torch
from . import forecast,scheduling,learning,diversity,capabilities
from .folds import cohort
from .runtime import load
from .rescore import score,masks,check,expand
from .data import split_rows
from .fixed import engine
from .analysis import forecast_intervals

def native(c,d,m):
    from .native import Backbone
    frozen=Backbone(c,{17:'chronos',18:'qwen'}[m],d)
    targets=[(i,h,k,r) for (i,h,k),r in masks(d,d.test).items() if h==1]
    rows=c.s.setdefault('rows',[])
    for n in range(len(rows),len(targets),128):
        group=targets[n:n+128];series=[]
        for i,h,k,r in group:
            a=split_rows(d.rows[i])[0]
            series.append(a[(a[:,1]==r[1])&(a[:,8]>=0),5][-16:].tolist())
        _,mu,sd=frozen(series)
        for (i,h,k,r),x,y,context in zip(group,mu.tolist(),sd.tolist(),series):
            rows.append([i,h,k,int(r[1]),float(r[5]),x,y,float(r[4]),float(r[9]),int(not context)])
        c.s.update(step=c.s.get('step',0)+1,examples=len(rows))
        c.poll()
    c.finish(dict(scores=score(rows),uncertainty=forecast_intervals(rows,d.fold),cold=sum(r[-1] for r in rows)))

def control(c,d,model,stage):
    generate=forecast.predictor(c,model,d,d.test,stage)
    targets=masks(d,d.test)
    rows=c.s.setdefault('counterfactual',[])
    groups=sorted(set((i,int(row[1]) if stage=='other-task' else -1) for (i,h,k),row in targets.items()))
    for n,(i,j) in enumerate(groups[c.s.get('counterfactual_step',0):],c.s.get('counterfactual_step',0)):
        a=d.rows[i].copy()
        prefix,stop=split_rows(a)
        if stage=='other-task':
            prefix[prefix[:,1]!=j,8]=-1
        elif stage=='swap':
            for v in np.unique(a[stop:,2]):
                ix=a[:,2]==v
                a[ix,6]=np.roll(a[ix,6],1)
        elif stage=='timing':
            for v in np.unique(a[stop:,2]):
                ix=a[:,2]==v
                a[ix,3]+=1.
                a[ix,12]=(a[ix,12]+1)%7
        elif stage=='rest':a[stop:,6]=0
        else:check(stage in ('remove','permute'),'unknown ablation')
        view=copy(d);view.rows={i:a};view.mask_rows=d.rows
        pred={(r[0],r[2]):r for r in generate(view,[i])}
        for (p,h,k),r in targets.items():
            if p!=i or j!=-1 and r[1]!=j:continue
            if (i,k) not in pred:
                # A timing change can move an event outside its original calendar window.
                raise ValueError('ablation must preserve the original target mask')
            row=list(pred[i,k]);row[1]=h
            rows.append(row)
        c.s['counterfactual_step']=n+1
        c.poll()
    check(len(rows)==len(targets),'missing ablation target')
    c.s['ablated']=forecast.summary(rows,d)
    if stage=='other-task':
        c.s.update(rows=rows,step=len(groups),examples=len(rows))
        c.finish(c.s['ablated'])

def run(c):
    r=c.job['settings'];fold=r['fold'];stage=r['stage']
    if stage=='analysis':
        from .inference import run as analyse
        return analyse(c)
    development=stage=='fork'
    d=cohort('study',fold,not development)
    e=cohort('environment',fold,not development)
    key=f"f{fold}-s{c.seed}-t{r['slot']}-fit"
    m=load(key,True)['model']
    check(m['preproc']==d.preproc and m['id']==r['model'],'wrong twin')
    if stage in ('conditional','history'):return forecast.run(c,d,m,stage)
    if stage=='native':return native(c,d,m['id'])
    if stage in ('remove','permute','swap','timing','rest','other-task'):
        control(c,d,m,stage)
        if stage=='other-task':return
    if stage=='disjoint':
        data=load(f'f{fold}-world-disjoint',True)
        d=cohort('left',fold,True);e=cohort('right',fold,True)
        m=data[str(m['id'])+'-left']['model']
        w=data[str(r['primary'])+'-right']['model']
    else:
        role='alternate' if stage=='alternate' else 'primary'
        w=load(f'f{fold}-world-{role}',True)['model']
    check(m['preproc']==d.preproc and w['preproc']==e.preproc and d.signature!=e.signature,'independent environment')
    twin=engine(c,d,m['id'],m)
    world=engine(c,e,w['id'],w)
    if stage=='fork':
        from .fork import run as fork
        return fork(c,d,e,twin,world,key)
    if stage=='explain':return capabilities.explain(c,d,twin,world)
    if stage=='learn':return learning.run(c,d,e,twin,world)
    if stage=='diverse':return diversity.run(c,d,e,twin,world,m,w)
    if stage in ('intervene','fixed'):
        universal=load(f'f{fold}-s1701-t0-feedback',True)['world_calibration']['primary']['universal']
        return capabilities.intervenability(c,d,e,twin,world,m,w,universal)
    return scheduling.run(c,d,twin,world,stage)

