import numpy as np,torch,time
from .neural import net_for
from .predict import predict
from p3.v1.dynamics import scores,predictions

def screen(c,d,fit):
    model=fit['model']
    if 'base' in model:
        rows=list(predictions(model,d,d.val,draws=512))
    else:
        c.cuda()
        net=net_for(model,'cuda')
        rows=predict(net,d,d.val)
    table=scores(rows)
    assert set(table)=={'1','5','14','30'} and len({tuple(r[:3]) for r in rows})==len(rows)
    c.s.update(rows=rows,step=1,examples=len(rows),lineage=c.job['dependencies'][0])
    c.finish(dict(table=table,seconds=c.elapsed(),adaptive='pending development feedback'))
