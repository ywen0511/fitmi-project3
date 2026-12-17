import numpy as np
from scipy.stats import rankdata
from .runtime import load
from .grid import CFG
from .dynamics import scores,criterion


def components(rows):
    a=np.asarray(rows)
    s=scores(a)
    y,p,std,u,gap=a[:,4:].T
    bias=[abs(np.mean((p-y)[ix])) for ix in (u<=.5,u>.5,gap<=7,gap>7) if ix.any()]
    return [criterion(a),(s['14']['rmse']+s['30']['rmse'])/2,
            float(abs(np.sqrt(p.var()+(std**2).mean())-y.std())),float(abs(np.mean(abs(y-p)<1.644854*std)-.9)),
            float(np.mean(bias)),s['30']['rmse']]


def run(c):
    names=CFG['panel']
    data=[load('panel-'+name) for name in names]
    ok=[i for i,r in enumerate(data) if r['metrics']['gate']['eligible']]
    assert ok
    rows=[np.array(r['validation_rows']) for r in data]
    assert all(np.array_equal(r[:,:5],rows[0][:,:5]) for r in rows)
    pts=np.unique(rows[0][:,0])
    stats=c.s.setdefault('rows',[])
    for k in range(len(stats),2001):
        idx=np.arange(len(rows[0]))
        if k:idx=np.concatenate([np.flatnonzero(rows[0][:,0]==i) for i in np.random.choice(pts,len(pts))])
        try:values=[components(r[idx]) for r in rows]
        except KeyError:values=None
        stats.append(values)
        c.s['step']=k+1
        if k%20==0:c.poll()
    v=np.array(stats[0])
    ranks=rankdata(v[ok,:5],axis=0).mean(1)
    costs=[r.get('seconds',0) for r in data]
    chosen=ok[min(range(len(ok)),key=lambda i:(ranks[i],v[ok[i],5],costs[ok[i]]))]
    c.s['winner']=names[chosen]
    c.finish(dict(winner=names[chosen],components=v.tolist(),eligible=[names[i] for i in ok],ranks=ranks.tolist(),
        intervals=np.quantile([x for x in stats[1:] if x],[.025,.975],axis=0).tolist()))
