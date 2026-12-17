"""Screening and refitting are separate jobs. Refit jobs never access selection outcomes."""
from .grid import registry,NEURAL
from .runtime import load
from .data import Cohort
from . import statistical as stat
import time


def choice(job):
    candidates=[load(key)['metrics'] for key in job['dependencies']]
    if not candidates or len(candidates)!=len(registry()[job['model']-1]['settings']):raise ValueError('incomplete tuning')
    return min(range(len(candidates)),key=lambda i:tuple(candidates[i][k] for k in ['objective','crps','seconds']))


def run(c):
    j=c.job
    m=j['model']
    if j['kind']=='development':
        d=Cohort('devworld' if m==4 else 'development')
        idx=0
    elif j['kind']=='refit':
        idx=choice(j)
        d=Cohort('panel')
    elif j['kind']=='inner':
        d=Cohort('inner')
        idx=j['settings']['configuration']
    else:raise ValueError('unknown stage')
    c.s["config"]=idx
    setting=registry()[m-1]['settings'][idx]
    if m in NEURAL:
        from .neural import train
        return train(c,d,setting)
    if m in (12,13,14):
        from .posterior import train
        return train(c,d,setting)
    if m not in [1,2,3,11]:raise ValueError('no implementation')
    s=c.s
    if 'model' not in s:
        model,coverage=stat.fit(d,m,setting)
        s.update(model=model,coverage=coverage,step={1:1,2:25,3:setting,11:1}[m],examples=coverage['eligible'],
                 selected=idx,lineage='fresh '+d.signature)
        c.poll(milestone=True)
    metrics=dict(coverage=s['coverage'],setting=setting)
    if j['kind']=='inner':
        s['rows'],result=stat.evaluate(s['model'],d,d.val)
        metrics.update(result)
    metrics['seconds']=c.elapsed()
    c.finish(metrics)
