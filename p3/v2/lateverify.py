"""Numerical validation for registered extensions. Never override the original verifier."""
import json,os,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .runtime import digest,dump,load
from .grid import registered,DIR,CFG,RUN,NEURAL,expand,sha
from .rescore import check,expand as targets,score,agreement
from .verify import close,exact
from .milestone import restored
from .data import Cohort

def selection(s):
    from .selection import receipt
    rows=s['panel'];metrics=s['metrics']
    exact(list(rows),range(1,22),'missing screen')
    d=Cohort('panel')
    architecture=json.loads((DIR/'architecture.json').read_text())
    for i in range(1,22):
        r=rows[i]
        check(r==metrics['rows'][i-1],'inconsistent eligibility')
        name='screen-'+str(i)
        receipt(name)
        x=targets(d,load(name,True)['rows'],d.val,True)
        t=score(x)
        agreement(t,r['table'])
        if i==1:
            check(not r['eligible'],'forecast floor promoted')
            continue
        k='fixed-'+str(i)
        verified=receipt(k)
        actual=load(k,True)
        y=np.stack([v['scores'].numpy().mean(0)-v['known'].numpy() for v in actual['plans']])
        a,b=np.triu_indices(48,1)
        axes=[.5*(t['1']['rmse']+t['5']['rmse']),.5*(t['14']['rmse']+t['30']['rmse']),
              np.mean([abs(v['coverage90']-.9) for v in t.values()]),np.abs(y[:,a]-y[:,b]).mean()]
        close(axes,r['axes'],'selection axes')
        close(np.mean([v['crps'] for v in t.values()]),r['crps'],'CRPS tie breaker')
        fit='refit-'+str(i)
        model=load(fit,True)
        close(model['metrics']['seconds'],r['seconds'],'cost tie breaker')
        ok=verified['stable'] and verified['feedback']['passed']
        if i in NEURAL:
            ok &= architecture[str(i)]['validated'] and receipt(fit)['overfit']
            for k in registered()[fit]['dependencies']:
                ok &= receipt(k)['overfit'] and not load(k,True)['metrics']['provisional']
        if i in (12,13,14,21):ok &= load('posterior',True)['metrics']['accepted']
        if i in (12,13,14):ok &= model['metrics']['converged']
        if i==11:ok &= model['model']['converged']
        check(ok==r['eligible']==(not r['reasons']),'wrong eligibility')
    winners=[]
    for group in CFG['groups']:
        ids=[i for i in group if rows[i]['eligible']]
        if not ids:
            winners.append(None)
            continue
        x=np.asarray([rows[i]['axes'] for i in ids])
        rank=np.stack([rankdata(v) for v in x.T]).T/len(x)
        valid=[]
        for j,i in enumerate(ids):
            best=not ((x<=x[j]).all(1)&(x<x[j]).any(1)).any()
            check(rows[i]['pareto']==best,'non-dominated set')
            close(rows[i]['percentile'],rank[j],'percentile ranks')
            if best:valid.append((max(rank[j]),rows[i]['crps'],rows[i]['seconds'],i))
        winners.append(min(valid)[-1])
    check(winners==metrics['winners'] and expand(winners)==s['expanded'] and sha(s['expanded'])==metrics['expanded'],'wrong promotion')
    ids=[i for i in CFG['generator'] if rows[i]['eligible']]
    check(len(ids)>0,'no supported environment')
    order=rankdata([rows[i]['generator'] for i in ids],axis=0).sum(1)
    expected=[i for _,_,_,i in sorted((v,rows[i]['table']['30']['rmse'],rows[i]['seconds'],i) for i,v in zip(ids,order))]
    check(metrics['worlds']==expected,'environment choice')
    return dict(screen=21,eligible=sum(int(v['eligible']) for v in rows.values()),filled=sum(i is not None for i in winners),worlds=len(ids))

def run(k):
    start=time.monotonic()
    job=registered()[k]
    base=Path(os.environ['V2_ROOT'])/'records'
    record=json.loads((base/(k+'.json')).read_text())
    info=json.loads((restored(k).parent/'provenance.json').read_text())
    check((base/(k+'.verified')).exists() and info['commit']==record['commit'] and info['job']==job,'wrong restoration')
    s=load(k,True)
    if job['kind']=='partition':
        from .partitions import validate
        result=validate(job['settings']['part'],s,Cohort('panel'))
    elif job['kind']=='selection':result=selection(s)
    elif job['kind']=='fold':
        from .foldverify import verify
        result=verify(k,s,job)
    else:raise ValueError('unhandled stage')
    check(result,'missing validation result')
    dump(base/(k+'.replayed'),dict(hash=digest(restored(k)),result=result,seconds=time.monotonic()-start,
                       verifier=code(k),run=RUN))
    print(k,'numerical reconstruction verified')

def code(k):
    if k.startswith('panelpart-') or k=='selection':return digest(Path(__file__))
    if k.startswith(('f0-','f1-')):return sha([digest(Path(__file__)),digest(Path(__file__).with_name('foldverify.py'))])
    return digest(Path(__file__).with_name('verify.py'))
