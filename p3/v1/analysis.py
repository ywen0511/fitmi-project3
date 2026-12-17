"""Patient-cluster resampling and paired simulation analysis. No policy selection."""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from .grid import CFG
from .runtime import load
from .data import Cohort
from p3 import protocol as pr


def interval(x):
    return np.quantile(x,[.025,.975],axis=0).tolist()


def contrast(x,indices):
    return dict(mean=float(x.mean()),ci=interval(x[indices].mean(1)))


def direction(ci):
    if ci[0]>0:return 'positive'
    if ci[1]<0:return 'negative'
    return 'uncertain'


def rank_test(quality,gain,names,idx):
    assert quality.shape==gain.shape and quality.shape[0]==len(names)
    def ranks(a):
        values=np.vstack([a.mean(1),a[:,idx].mean(2).T])
        return rankdata(-values,axis=1)
    a,b=ranks(quality),ranks(gain)
    left=a-a.mean(1,keepdims=True)
    right=b-b.mean(1,keepdims=True)
    denom=np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)
    values=(left*right).sum(1)/np.where(denom>0,denom,1.)
    flips=[[u,v] for j,u in enumerate(names) for k,v in enumerate(names) if a[0,j]<a[0,k] and b[0,j]>b[0,k]]
    valid=denom[1:]>0
    ci=interval(values[1:][valid]) if valid.any() else [-1.,1.]
    return dict(n=quality.shape[1],rho=float(values[0]) if denom[0] else None,ci=ci,direction=direction(ci),
        valid=int(valid.sum()),names=names,quality=a[0].tolist(),gain=b[0].tolist(),reversals=flips)


def outcomes(rows,people):
    assert len(rows)==len(people)*8
    data={}
    for r in rows:
        k=r['person'],r['rep']
        assert k not in data and r['noise']==[5101,*k] and r['violations']==0
        a=pr.validate(np.vstack([r['actions'],np.zeros((14,10))]),integral=True)
        assert 4320-a.sum()==r['unused']
        y=np.array(r['tests'])
        assert y.shape==(14,10)
        gain=pr.score(y[-1],78)-pr.score(y[0],52)
        assert abs(gain-r['gain'])<1e-7
        data[k]=[gain,r['S1'],r['S2'],r['unused'],r['caps'],r['latency'],*r['task']]
    return np.array([[data[int(i),j] for j in range(8)] for i in people]).mean(1)


def measures(read,m,seed,people):
    suffix=m+'-'+str(seed)
    y=outcomes(read('cem-'+suffix)['rows'],people)
    f=read('forecast-'+suffix)['rows']
    assert len(set(tuple(r[:3]) for r in f))==len(f)
    by=defaultdict(list)
    for r in f:by[r[0],r[1]].append((r[4]-r[5])**2)
    score={}
    for h in (1,5,14,30):
        score['forecast'+str(h)]=[float(-np.mean(by[i,h])) if (i,h) in by else np.nan for i in people]
    for kind,key in [('explain','mae'),('intervene','regret'),('learn','regret'),('diverse','crps')]:
        rows=read(kind+'-'+suffix)['rows']
        assert len(rows)==(240 if kind=='learn' else 30)
        if kind=='learn':
            for axis in ('observations','weeks'):
                for k in ([0,5,10,20] if axis=='observations' else [0,2,4,8]):
                    sub={r['person']:r for r in rows if r['axis']==axis and r['k']==k and r['available']}
                    score[axis+str(k)]=[sub[i]['frozen']['regret']-sub[i]['updated']['regret'] if i in sub else np.nan for i in people]
        else:
            sub={r['person']:r for r in rows}
            score[kind]=[-sub[i][key] for i in people]
    keys=sorted(tuple(r[:3]) for r in f)
    return y,score,keys


def analyze(read,people,seeds,tick=lambda:None):
    names=CFG['twins']
    win=read('selection')['winner']
    rng=np.random.default_rng(6101)
    idx=rng.integers(len(people),size=(2000,len(people)))
    gains={};quality={};summary={};mask=None
    for m in names:
        rows=[measures(read,m,seed,people) for seed in seeds]
        if mask is None:mask=rows[0][2]
        assert all(r[2]==mask for r in rows)
        gain=np.stack([r[0] for r in rows])
        gains[m]=gain.mean(0)
        quality[m]={k:np.mean([r[1][k] for r in rows],axis=0) for k in rows[0][1]}
        summary[m]=dict(gain=contrast(gains[m][:,0],idx),seed_means=gain[:,:,0].mean(1).tolist(),
                        seed_sd=float(gain[:,:,0].mean(1).std()) if len(rows)>1 else None,
                        tasks=gains[m][:,6:].mean(0).tolist(),unused=float(gains[m][:,3].mean()),caps=float(gains[m][:,4].mean()))
        tick()
    for prefix in ['policy','library']:
        for method in [*CFG['policies'],'random']:
            if method=='cem' and prefix=='policy':continue
            key=prefix+'-'+method
            block=np.stack([outcomes(read(key+'-'+str(seed))['rows'],people)
                            for seed in (seeds if method in ('ppo','rppo') else seeds[:1])])
            gains[key]=block.mean(0)
            summary[key]=dict(gain=contrast(gains[key][:,0],idx),seed_means=block[:,:,0].mean(1).tolist(),
                seed_sd=float(block[:,:,0].mean(1).std()) if len(block)>1 else None)
    for key in ['population','frozen']:
        gains[key]=outcomes(read('control-'+key)['rows'],people)
        summary[key]=dict(gain=contrast(gains[key][:,0],idx))
    for k,a in gains.items():
        for j,variant in enumerate(['main','S1','S2']):
            summary[k][variant]=contrast(a[:,j]-gains['p4c'][:,j],idx)
    ranks={}
    common=np.logical_and.reduce([np.isfinite(v) for k,v in quality[names[0]].items() if k.startswith('forecast')])
    for key in quality[names[0]]:
        x=np.stack([quality[m][key] for m in names])
        assert np.all(np.isfinite(x)==np.isfinite(x[0]))
        for label,keep in [('eligible',np.isfinite(x[0]))]+([('common',common)] if key.startswith('forecast') else []):
            n=int(keep.sum())
            if n<2:continue
            indices=rng.integers(n,size=(2000,n))
            for group in [names,[m for m in names if m!=win]]:
                selected=[names.index(m) for m in group]
                gain=np.stack([gains[m][:,0] for m in group])
                k='-'.join([key,label,'all' if group==names else 'excluded'])
                ranks[k]=rank_test(x[selected][:,keep],gain[:,keep],group,indices)
        tick()
    disc=read('control-disjoint')['comparisons']
    delta=outcomes(disc['rival']['rows'],people)[:,0]-outcomes(disc['anchor']['rows'],people)[:,0]
    return dict(summary=summary,ranks=ranks,disjoint=contrast(delta,idx),resamples=2000,
        winner=max(names,key=lambda m:summary[m]['gain']['mean']),people=len(people))


def run(c):
    seeds=CFG['training'][:1] if c.job['model']=='first' else CFG['training']
    d=Cohort()
    def tick():
        c.s['step']=c.s.get('step',0)+1
        c.poll()
    report=analyze(load,d.cases,seeds,tick)
    from .evidence import ledger,ablate
    c.s["evidence"]=ledger()
    for name in ("chronos","qwen"):
        for seed in seeds:
            key="fit-"+name+"-"+str(seed)
            c.s.setdefault("ablations",{})[key]=ablate(load(key)["model"],d,d.cases)
            tick()
    c.s['report']=report
    c.finish(dict(winner=report['winner'],people=30,models=9,resamples=2000))
