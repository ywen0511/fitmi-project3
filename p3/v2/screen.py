from .data import Cohort
from .runtime import load
from . import statistical

def run(c):
    d=Cohort('panel')
    m=c.job['model']
    fit=load('refit-'+str(m))
    if m in (1,2,3,11):
        rows,metrics=statistical.evaluate(fit['model'],d,d.val)
        c.s.update(rows=rows,step=1,examples=len(rows),lineage='refit-'+str(m))
        c.finish(dict(metrics,coverage=fit['coverage'],adaptive='forecast only' if m==1 else 'pending feedback'))
    else:
        from .validation import screen
        screen(c,d,fit)
