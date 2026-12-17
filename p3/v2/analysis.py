"""Paired patient resampling with replicate and training-seed averaging before resampling."""
import numpy as np
from scipy.stats import rankdata
from .grid import CFG
from .rescore import check

def indices(n,fold):
    check(n>=2,'insufficient clusters')
    return np.random.default_rng([6101,fold]).integers(0,n,(CFG['analysis']['bootstrap'],n))

def estimate(point,draws):
    finite=np.isfinite(draws)
    check(np.isfinite(point) and finite.all() and len(draws)==2000,'invalid uncertainty')
    return dict(point=float(point),interval=np.quantile(draws,[.025,.975]).tolist())

def paired(y,x,fold):
    # Both arrays: patient, training seed, paired replicate.
    a=np.asarray(y)-np.asarray(x)
    check(a.ndim==3 and np.isfinite(a).all() and np.shape(y)==np.shape(x),'unpaired gain')
    per_person=a.mean((1,2))
    seed=a.mean((0,2))
    draws=per_person[indices(len(a),fold)].mean(1)
    result=estimate(per_person.mean(),draws)
    return dict(result,patients=len(a),seed_estimates=seed.tolist(),seed_sd=float(np.std(seed,ddof=1)) if len(seed)>1 else None,
                benefit=result['interval'][0]>0)

def ranks(a):
    return rankdata(-a,method='average',axis=-1)

def relation(x,y,fold,error=True):
    # Matching masks must be applied identically to every input before this call.
    x=np.asarray(x);y=np.asarray(y)
    check(x.shape==y.shape and x.ndim==2 and np.isfinite(x).all() and np.isfinite(y).all(),'association axes')
    n,m=x.shape
    draws=indices(n,fold)
    ix=np.vstack([np.arange(n),draws])
    a=ranks(x[ix].mean(1)*(-1 if error else 1))
    b=ranks(y[ix].mean(1))
    u=a-a.mean(1,keepdims=True)
    v=b-b.mean(1,keepdims=True)
    den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    ok=den>0
    rho=np.divide((u*v).sum(1),den,out=np.zeros(len(u)),where=ok)
    lo,hi=np.triu_indices(m,1)
    dx=a[:,lo]-a[:,hi];dy=b[:,lo]-b[:,hi]
    reverse=dx*dy<0
    tie=dx*dy==0
    return dict(models=m,patients=n,interval=np.quantile(rho[1:][ok[1:]],[.025,.975]).tolist() if ok[1:].all() else None,
        undefined=int((~ok[1:]).sum()),spearman=float(rho[0]) if ok[0] else None,rank_x=a[0].tolist(),rank_y=b[0].tolist(),
        reversed_pairs=np.stack([lo,hi],1)[reverse[0]].tolist(),ties=int(tie[0].sum()),
        reversal_count_interval=np.quantile(reverse[1:].sum(1),[.025,.975]).tolist())

def forecast_intervals(rows,fold):
    a=np.asarray(rows)
    out={}
    for h in np.unique(a[:,1]):
        x=a[a[:,1]==h]
        y=x[:,4];mu=x[:,5];sd=x[:,6]
        e=abs(y-mu)
        stats=np.stack([e**2,e,e<=1.644854*sd,e<=1.959964*sd],1)
        b=np.stack([stats[x[:,0]==person].mean(0) for person in np.unique(x[:,0])])
        res=b[indices(len(b),fold)].mean(1)
        res[:,0]=np.sqrt(res[:,0])
        out[str(int(h))]=dict(zip(['rmse','mae','coverage90','coverage95'],np.quantile(res,[.025,.975],0).T.tolist()))
    return out
