from .runtime import load
from .data import Cohort
from .grid import CFG
from .posterior import optimize
from .dynamics import criterion,predictions,scores,gate
import numpy as np


def run(c):
    job=c.job
    kind=job['kind']
    name=job['model']
    if kind=='environment':name=load('selection')['winner']
    d=Cohort(kind if kind in ('panel','environment') else 'study')
    s=c.s
    if not name.startswith("p4") and not s.get("trained"):
        import os,sys,subprocess,torch
        if not os.environ.get("V1_FIT_CHILD"):
            code=subprocess.call([sys.executable,*sys.argv],env=dict(os.environ,V1_FIT_CHILD="1"))
            if code:raise SystemExit(code)
            c.__init__(job)
            assert c.s["trained"]
            return run(c)
    if name.startswith('p4'):
        assert load('posterior-check')['metrics']['passed']
        def validate(model):
            return criterion(list(predictions(model,d,d.val)))
        p,q,model=optimize(c,d,name,CFG['vi']['steps'],c.seed,validate)
        s['convergence']=float(abs(np.mean(s['elbo'][-25:])-np.mean(s['elbo'][-50:-25]))/max(1e-9,abs(np.mean(s['elbo'][-25:]))))
        s['converged']=s['convergence']<CFG['vi']['convergence_relative']
    else:
        from .neural import fit
        model=fit(c,d,name)
        if not s.get("trained"):
            s.update(trained=True,peak=torch.cuda.max_memory_allocated() if c.gpu_start else 0)
            c.save()
            return
    s['family']=name
    s['seconds']=c.elapsed()
    rows=list(predictions(model,d,d.val,draws=128))
    s['validation_rows']=rows
    model.pop('_net',None)
    info=dict(family=name,criterion=criterion(rows),validation=scores(rows),selected=s['selected'],converged=s.get('converged'))
    if kind=='panel':info['gate']=gate(model,d)
    model.pop('_net',None)
    c.finish(info)
