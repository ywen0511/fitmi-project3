"""Separate matched comparisons. All counterfactual outcomes are simulated."""
import json,time
import numpy as np
import torch
from scipy.stats import spearmanr
from p3 import protocol as pr
from p3.study import history
from .dynamics import initialize,rollout,event,predictions,scores
from .grid import DIR
from .runtime import load
from .posterior import perturb,condition
from .data import Cohort,split_rows,targets
PLANS=np.array([pr.validate(np.vstack([np.tile(x,(24,1)),np.zeros((14,10))]),integral=True)
    for x in json.loads((DIR/'library.json').read_text())])


def curve(model,d,a):
    r,total,t=initialize(model,d,a)
    curves=[]
    for j in d.ids:
        vals=[]
        for minutes,rest in [(k,1) for k in (0,1,3,6)]+[(3,k) for k in (1,7,14,30)]:
            rates=[]
            for m in [0,minutes]:
                u=r[j].copy()
                dose=event(u,m*60.,0.,total,t,d.mean,d.sd)[3]
                rates.append(event(u,0.,float(rest),total+dose,t+rest,d.mean,d.sd)[0])
            vals.append(rates[1]-rates[0])
        curves.append(vals)
    return np.array(curves)


def paths(model,d,a,plans,n,seed,update=True,stream=1):
    if 'base' in model:
        p,_,sd=condition(model,d,a if update else a[:0])
    else:
        r,total,t=initialize(model,d,a,update)
        sigma=r[:,4]/np.sqrt(1+np.bincount(a[:,1].astype(int),minlength=20))
    out=np.empty((n,len(plans),14,10))
    for rep in range(n):
        rng=np.random.default_rng([seed,rep,0])
        z=np.random.default_rng([seed,rep,stream]).standard_normal((183,10))
        if 'base' in model:
            q=perturb(model,p,sd,rng)
            _,u,total,t=history(a,q,len(a),d.mean,d.sd,update)
            u=np.pad(u,((0,0),(0,12)))
        else:
            u=r.copy()
            u[:,0]+=rng.normal(size=20)*sigma
        for k,x in enumerate(plans):
            out[rep,k]=rollout(u[d.ids].copy(),total,t,x,d.mean,d.sd,z)[0]
    return out


def intervention(model,d,a,seed,update=True,stream=1):
    y=paths(model,d,a,PLANS,16,seed,update)
    return (pr.score(y[:,:,-1],78)-pr.score(y[:,:,0],52)).mean(0)


def compare(p,q):
    diff=p-q
    err=(diff[:,None]-diff[None,:])[np.triu_indices(32,1)]
    return dict(predicted=p.tolist(),reference=q.tolist(),pair_errors=err.tolist(),mae=float(abs(err).mean()),
        rank=float(spearmanr(p,q).statistic) if np.ptp(p)*np.ptp(q)>0 else 0.,top=int(p.argmax()==q.argmax()),
        regret=float(q.max()-q[p.argmax()]))


def diversity(model,d,a,patient,e,b,seed):
    plans=PLANS[[0,1,12]]
    y=paths(model,d,a,plans,128,seed)
    paired=paths(model,d,a,plans,128,seed,stream=3)
    within=np.square(y-paired).mean(0)/2
    truth=paths(patient,e,b,plans,128,seed+10000)
    rng=np.random.default_rng([seed,2])
    measured=np.maximum(0,np.rint(15*(y+pr.NOISE*rng.normal(size=y.shape)))/15)
    obs=np.maximum(0,np.rint(15*(truth+pr.NOISE*rng.normal(size=y.shape)))/15)
    ranks=np.arange(1,129)[:,None,None,None]
    ordered=np.sort(measured,axis=0)
    crps=np.abs(measured-obs).mean(0)-((2*ranks-129)*ordered).sum(0)/128**2
    stats=dict(crps=float(crps.mean()),endpoint_sd=y[:,:,-1].std(0).mean().item(),
        measurement=float((measured-y).var(0).mean()),baseline_parameter=float(y[:,:,0].var(0).mean()),
        change_variance=float((y[:,:,-1]-y[:,:,0]).var(0).mean()))
    stats["process"]=float(within.mean())
    stats["parameter"]=float((y.var(0,ddof=1)-within).mean())
    centered=y-y.mean(0)
    stats['lag']=float(np.corrcoef(centered[:,:,1:].ravel(),centered[:,:,:-1].ravel())[0,1])
    for k in [90,95]:
        lo,hi=np.quantile(measured,[(100-k)/200,1-(100-k)/200],axis=0)
        stats['coverage'+str(k)]=float(((obs>=lo)&(obs<=hi)).mean())
        stats['width'+str(k)]=float((hi-lo).mean())
    return stats,torch.tensor(np.stack([y,measured,truth,obs,paired]),dtype=torch.float32)


def run(c):
    d,e=Cohort(),Cohort('environment')
    model=load(c.job['dependencies'][1])['model']
    patient=load('environment')['model']
    assert patient['preproc']['split']!=model['preproc']['split']
    kind=c.job['kind']
    rows=c.s.setdefault('rows',[])
    jobs=[(int(i),axis,k) for i in d.cases for axis,levels in
          ([('observations',[0,5,10,20]),('weeks',[0,2,4,8])] if kind=='learn' else [('visits',[5])]) for k in levels]
    for i,axis,k in jobs[len(rows):]:
        a=split_rows(d.rows[i],axis,k)[0]
        b=split_rows(e.rows[i],axis,k)[0]
        seed=5101+int(i)*100+k
        row=dict(person=i,axis=axis,k=k,n=len(a))
        if kind=='explain':
            p,q=curve(model,d,a),curve(patient,e,b)
            def sign(x):return np.sign(x)*(abs(x)>1e-4)
            row.update(predicted=p.tolist(),reference=q.tolist(),error=abs(p-q).tolist(),agreement=(sign(p)==sign(q)).tolist(),
                       mae=float(abs(p-q).mean()),recovery=float(abs(p[:,4:]-q[:,4:]).mean()))
        elif kind=='intervene':
            row.update(compare(intervention(model,d,a,seed),intervention(patient,e,b,seed)))
        elif kind=='diverse':
            info,paths_tensor=diversity(model,d,a,patient,e,b,seed)
            c.s.setdefault('paths',[]).append(paths_tensor)
            row.update(info)
        else:
            available=bool(targets(d.rows[i],axis,k)) and (axis!='observations' or len(a)==k)
            row['available']=available
            if available:
                q=intervention(patient,e,b,seed)
                for mode in ['frozen','updated']:
                    update=mode=='updated'
                    start=time.perf_counter()
                    forecast=list(predictions(model,d,[i],axis,k,update))
                    state=initialize(model,d,a,update)[0]
                    elapsed=time.perf_counter()-start
                    if not update:initial=state
                    row[mode]=dict(cost=elapsed,change=float(np.linalg.norm(state-initial)),forecast=forecast,score=scores(forecast),
                        **compare(intervention(model,d,a,seed,update),q))
                row['regret']=row['updated']['regret']
        rows.append(row)
        c.s.update(examples=len(rows),step=len(rows))
        c.poll(milestone=kind!='learn' or len(rows)%8==0)
    key=dict(explain='mae',intervene='regret',learn='regret',diverse='crps')[kind]
    c.finish(dict(measure=key,mean=float(np.mean([r[key] for r in rows if key in r])),patients=len(d.cases),rows=len(rows)))
