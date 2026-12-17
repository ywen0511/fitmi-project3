import numpy as np
from .runtime import load
from .data import Cohort,split_rows
from .dynamics import predictions,scores,future,initialize
from .posterior import condition


def run(c):
    d=Cohort()
    model=load(c.job['dependencies'][1])['model']
    rows=c.s.setdefault('rows',[])
    for pos in range(c.s.get('step',0),len(d.test)):
        i=d.test[pos]
        a=d.rows[i]
        prefix,n=split_rows(a)
        if pos<5 and n<len(a):
            r,total,t=initialize(model,d,prefix)
            b=a[n:].copy()
            expected=future(r.copy(),total,t,b,d.mean,d.sd)
            b[:,[4,5,7,10]]=np.nan
            assert np.array_equal(expected,future(r.copy(),total,t,b,d.mean,d.sd))
            b[:,6]=0.
            assert np.any(expected!=future(r.copy(),total,t,b,d.mean,d.sd))
        if 'base' in model and i in d.cases:
            c.s.setdefault('summaries',[]).append([int(i),[[x.tolist() for x in condition(model,d,a[:k])[1:]] for k in (0,5,10,20)]])
        rows.extend(predictions(model,d,[i],draws=128))
        c.s.update(step=pos+1,examples=len(rows))
        c.poll(milestone=(pos+1)%20==0)
    assert len({tuple(r[:3]) for r in rows})==len(rows)
    c.finish(dict(conditional=scores(rows),paired=scores([r for r in rows if r[0] in d.cases]),
        history_only='unsupported',information='supplied future task, time and observed seconds as prescribed duration proxy'))
