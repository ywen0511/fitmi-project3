"""Use restored artifacts only. No credentials and no GPU required."""
import json,os,sys
from pathlib import Path
import numpy as np
import torch
from p3.v1.grid import CFG,DIR,ROOT
from p3.v1.runtime import load,dump
from p3.v1.data import Cohort
from p3.v1.analysis import analyze,outcomes
from p3.v1.dynamics import predictions
from p3.v1.schedule import context,week,advance,summarize,plan
from p3.v1 import native
from p3.recovery import digest
base=Path(os.environ['UCB_PROJ_ENV']).parent
records=base/'records-r1'
jobs=json.loads((DIR/'cells.json').read_text())


def read(k):return load(k,restored=True)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for name in a:
            if name not in ('latency','elapsed','cost'):compare(a[name],b[name])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(float,int)):np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)
    else:assert a==b


def replay(k,d,e,patient):
    j=jobs[k]
    obj=read(k)
    # First ascending paired patient, replicate zero. Forecast sample includes the full paired cohort.
    if j['kind']=='forecast':
        twin=read(j['dependencies'][1])['model']
        expected=[r for r in obj['rows'] if r[0] in d.cases]
        actual=list(predictions(twin,d,d.cases,draws=128))
        compare(actual,expected)
    elif j['kind'] in ('cem','policy') or k in ('control-frozen','control-population'):
        rows=obj['rows']
        outcomes(rows,d.cases)
        i=int(d.cases[0])
        twin=read(j['dependencies'][1])['model']
        method=j['model'] if j['kind']=='policy' else 'cem'
        policy=read(j['dependencies'][2])['policy'] if method in ('ppo','rppo') else None
        update=j['model'] not in ('population','frozen')
        x=context(patient,twin,i,0,d,e,update,j['model']=='population')
        while x['week']<26:week(x,d,e,i,0,method,j['settings'].get('restricted',False),update,policy)
        advance(x,d,e,182,0,update)
        compare(summarize(x,i,0),rows[0])
    elif j['kind']=='analysis':
        seeds=CFG['training'] if k=='analysis' else [1701]
        compare(analyze(read,d.cases,seeds),obj['report'])
    elif j['kind']=='ppo':
        assert obj['metrics']['decisions']>=250000 and obj['metrics']['validations']>=5
    elif j['kind'] in ('fit','tune','panel','environment'):
        model=obj['model']
        if 'weights' in model:
            from p3.v1.neural import Response
            Response(model['name'],model['width'],model['dim']).float().load_state_dict(model['weights'])
        else:assert torch.isfinite(model['global_cholesky']).all()
    elif j['kind']=='diverse':
        assert len(obj['paths'])==30 and all(tuple(x.shape)==(5,128,3,14,10) for x in obj['paths'])
    return dict(key=k,source=json.loads((records/(k+'.json')).read_text())['commit'],status='passed')


if __name__=='__main__':
    native.load=read
    d,e=Cohort(),Cohort('environment')
    patient=read('environment')['model']
    keys=sys.argv[1:] or list(jobs)
    for k in keys:
        receipt=records/(k+'.verified')
        assert receipt.exists(),k
        evidence=replay(k,d,e,patient)
        evidence['receipt']=digest(receipt)
        dump(records/(k+'.replayed'),evidence)
        print(k,'checked',flush=True)
