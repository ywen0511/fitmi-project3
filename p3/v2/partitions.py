"""Partition only the outer patient loop. Keep the full simulated batch and keyed streams."""
import json,os
from pathlib import Path
import numpy as np
import torch
from p3.recovery import Recovery,digest
from .grid import DIR,CFG,build,RUN
from .data import Cohort
from .fixed import engine,simulate,simulated_truth,analyse
from .runtime import load
from .loop import pack
from .rescore import check

def members(d,n):
    edges=json.loads((DIR/'panel_partitions.json').read_text())['partition']
    check(edges==[0,9,16,23,30,37,44,51] and len(d.val)==51,'panel coverage')
    return list(map(int,d.val[edges[n]:edges[n+1]]))

def inherited(c):
    root=Path(os.environ['V2_ROOT'])
    pin=json.loads((DIR/'panel_partitions.json').read_text())['original']
    job=build()['fixed-18']
    src=root/'revisions'/pin/'runs'
    meta=json.loads((root/'attempts'/pin/'fixed-18.json').read_text())
    check(meta['status']=='paused' and meta['commit']==pin and meta['pid'] is None,'live original')
    old=Recovery(job,commit=pin,store=src/'recovery-store')
    point=old.latest()
    receipt=json.loads((src/job['stage']/'last-recovery.json').read_text())
    check(receipt['round_trip_verified'] and receipt['generations'][old.key]==[point.name,digest(point/'snapshot.json')],'unverified checkpoint')
    state=torch.load(point/'state.pt',map_location='cpu',weights_only=True)
    check(state['signature']==[pin,old.key,job['inputs'],job['config']],'original signature')
    check(not state['payload'].get('blocks'),'unexpected feedback access')
    c.s.update(state['payload'])
    c.s.update(lineage=pin,source_generation=digest(point/'state.pt'),recovery=receipt['tag'])
    c.previous=state['seconds'];c.gpu_time=state['gpu_seconds']
    torch.set_rng_state(state['torch']);c.cuda_rng=state['cuda']
    c.poll(milestone=True)

def run(c):
    number=c.job['settings']['part']
    d=Cohort('panel')
    people=members(d,number)
    if not number and 'source_generation' not in c.s:inherited(c)
    saved=c.s.setdefault('plans',[])
    check([a['person'] for a in saved]==people[:len(saved)],'inconsistent previous cohort')
    model=load('refit-18',True)['model']
    check(model['preproc']==d.preproc and model['id']==18,'wrong adapter')
    twin=engine(c,d,18,model)
    for i in people[len(saved):]:
        a=simulate(twin,i,5101,n=16,stream=1,chunk=48,poll=c.poll,recovery=c.s.setdefault('boundary',{}))
        scores=analyse(a)
        saved.append(pack(dict(person=i,paths=a,scores=scores,known=simulated_truth(d,i),peak=float(abs(a).max()))))
        c.s.update(step=len(saved),examples=len(saved)*16*48)
        c.poll(milestone=True)
    check(len(saved)==len(people) and not c.s['boundary'],'missing paths')
    c.finish(dict(patients=len(saved),plans=48,reps=16,part=number,seconds=c.elapsed()))

def validate(n,s,d):
    people=members(d,n)
    check([r['person'] for r in s['plans']]==people and not s['boundary'],'partition rows')
    check(s['backbone']['post_prefix']>0 and s['backbone']['invalidations']>0,'no backbone refresh')
    from p3 import protocol as pr
    w,beta=pr.weights('main')
    for r in s['plans']:
        x=r['paths'].numpy()
        check(x.shape==(16,48,14,10) and np.isfinite(x).all(),'panel path shape')
        q=((x[:,:,13]-x[:,:,0])*beta/pr.SD).sum(2)+w['zetaT']*np.log(79/53)/.9449
        np.testing.assert_allclose(q,r['scores'].numpy(),rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(simulated_truth(d,r['person']),r['known'].numpy(),rtol=1e-6,atol=1e-7)
    return dict(patients=len(people),paths=len(people)*16*48)

def merge(c,d):
    from .milestone import restored
    rows=[];sources=[]
    for n in range(7):
        k='panelpart-'+str(n)
        s=load(k,True)
        validate(n,s,d)
        sources.append(dict(key=k,hash=digest(restored(k)),stats=s['backbone']))
        rows.extend(s['plans'])
    check([r['person'] for r in rows]==list(d.val) and len(set(d.val))==51,'partition union')
    c.s.update(plans=rows,partitions=sources,step=len(rows),examples=51*16*48)
    c.poll(milestone=True)
