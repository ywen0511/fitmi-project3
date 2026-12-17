"""Sensitivity analyses with independent model lineages."""
import sys,os,subprocess
import torch
import numpy as np
from .grid import CFG
from .runtime import load
from .data import Cohort
from .schedule import simulate
from .dynamics import criterion,predictions
from .posterior import optimize
from .neural import fit


def disjoint(c):
    d,e=Cohort('right'),Cohort('left')
    assert not set(d.train)&set(e.train)
    rival=min(CFG['twins'][3:],key=lambda m:load('fit-'+m+'-1701')['metrics']['criterion'])
    assert rival=='gru' and load('selection')['winner']=='gru'
    for j,(role,cohort) in enumerate([('patient',e),('rival',d),('anchor',d)]):
        bank=c.s.setdefault('bank',{})
        if role in bank:continue
        if j<2 and not os.environ.get('V1_DISJOINT'):
            code=subprocess.call([sys.executable,*sys.argv],env=dict(os.environ,V1_DISJOINT='1'))
            if code:raise SystemExit(code)
            c.__init__(c.job)
            assert role in c.s['bank']
            continue
        if j<2:
            if not c.s.get('step'):torch.manual_seed(7101+j)
            c.job['settings']['width']=64 if j==0 else load('fit-gru-1701')['model']['width']
            model=fit(c,cohort,'gru')
            del c.job['settings']['width']
        else:
            def check(m):return criterion(list(predictions(m,d,d.val)))
            model=optimize(c,d,'p4c',300,7103,check)[2]
        bank[role]=dict(model=model,curve=c.s['curve'],selected=c.s['selected'],split=cohort.signature)
        c.s=dict(bank=bank,peak=max(c.s.get('peak',0),torch.cuda.max_memory_allocated() if j<2 else 0))
        c.save()
        if j<2:return
    for role in ['anchor','rival']:
        if role in c.s.get('comparisons',{}):continue
        bank=c.s['bank']
        saved=c.finish
        def keep(metrics):
            for entry in bank.values():entry['model'].pop('_net',None)
            comparisons=c.s.setdefault('comparisons',{})
            comparisons[role]=dict(rows=c.s['rows'],metrics=metrics)
            c.s=dict(bank=bank,comparisons=comparisons,peak=c.s['peak'])
            c.save()
        c.finish=keep
        simulate(c,bank['patient']['model'],bank[role]['model'],d,e,'cem')
        c.finish=saved
    c.finish({k:v['metrics'] for k,v in c.s['comparisons'].items()})


def run(c):
    m=c.job['model']
    if m=='disjoint':return disjoint(c)
    if m in ('population','frozen'):
        return simulate(c,load('environment')['model'],load('fit-p4c-1701')['model'],Cohort(),Cohort('environment'),
                        'cem',update=False,population=m=='population')
    names=CFG['twins']
    if m=='exclude-family':names=[x for x in names if x!=load('selection')['winner']]
    outcome=m.upper() if m in ('s1','s2') else 'gain'
    rows=c.s.setdefault('rows',[])
    for name in names[len(rows):]:
        a=load('cem-'+name+'-1701')['rows']
        assert len(a)==240
        rows.append(dict(name=name,keys=[[r['person'],r['rep']] for r in a],values=[r[outcome] for r in a]))
        c.s['step']=len(rows)
        c.poll(milestone=True)
    c.finish(dict(outcome=outcome,means={r['name']:float(np.mean(r['values'])) for r in rows}))
