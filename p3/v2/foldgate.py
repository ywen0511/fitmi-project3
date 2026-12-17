"""Fold-local qualification never receives final cases or another fold's scores."""
import json
from .fixed import engine
from .folds import cohort
from .grid import DIR
from .runtime import load
from .milestone import probes
from p3.cohort import load as cohort_data

def run(c):
    r=c.job['settings']
    fold,seed=r['fold'],r['seed']
    d=cohort('study',fold)
    mask=d.val[cohort_data()['in_a'][d.val]]
    key=c.job['id'].removesuffix('feedback')+'fit'
    model=load(key,True)['model']
    if d.preproc!=model['preproc']:raise ValueError('fold mismatch')
    expected=json.loads((DIR/'fold_probes.lock').read_text())[str(fold)][str(seed)]
    twin=engine(c,d,r['model'],model)
    gate=probes(twin,d,key,c.s,c.poll,mask,seed,expected)
    c.s.update(step=len(c.s['ids']),examples=len(c.s['ids'])*64*8*2)
    evidence={}
    if r['slot']==0 and seed==1701:
        from .fixed import simulated_truth
        import numpy as np
        e=cohort('environment',fold)
        common=json.loads((DIR/'world_probes.lock').read_text())[str(fold)]
        control=np.stack([simulated_truth(e,i) for i in mask])
        evidence['heterogeneous_fixture']=int(len(np.unique(control.argmax(1))))
        if np.ptp(control,axis=0).max()<=1.e-7:raise ValueError('insensitive fixture')
        for role in ('primary','alternate'):
            world=f'f{fold}-world-{role}'
            data=load(world,True)['model']
            if data['preproc']!=e.preproc:raise ValueError('shared environment transform')
            simulator=engine(c,e,data['id'],data)
            store=c.s.setdefault(world,{})
            evidence[role]=probes(simulator,e,world,store,c.poll,mask,3101,common)
    c.finish(dict(feedback=gate,validation_A=len(mask),seed=seed,fold=fold,worlds=evidence))
