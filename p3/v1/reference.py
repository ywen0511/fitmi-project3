import numpy as np
from p3 import protocol as pr
from p3.cohort import config
from p3.pilot import reference


def run(cell):
    h,between=reference()
    ids=[list(h['task_names']).index(t) for t in pr.TASKS]
    w=config('word')
    rows=cell.s.setdefault('rows',[])
    for i in range(len(rows),6):
        draw=[0,1999,3999][i//2]
        name=['P0','P2'][i%2]
        a=pr.validate(pr.fixed(name),integral=True)
        assert a.sum()==(0 if name=='P0' else 4320) and not a[168:].any()
        x=h['draws'][draw]
        u=x[145:].reshape(146,8)
        base=x[:6]+x[11:131].reshape(20,6)[ids]+u[:,None,:6]
        base[:,:,2]+=(between@x[9:11])[:,None]
        b,D,k,tau,_,_=np.moveaxis(np.exp(base),2,0)
        memory=np.zeros((len(u),10));total=np.zeros(len(u));scores=[];caps=0
        for day in range(183):
            memory*=np.exp(-1/tau)
            for test in ([True] if day in pr.TEST_DAYS else [])+([False] if day<168 else []):
                if test:scores.append(pr.score(b+memory,52+day/7))
                minutes=np.full(10,.25) if test else a[day]
                dose,hit=pr.dose(minutes,b+memory,D)
                y=b+memory+D*dose**.3
                assert np.allclose(dose,np.minimum(2.073,minutes*60/pr.P95*y),atol=1e-7,rtol=0)
                z=(np.log1p(np.stack([total,total*0+day],1))-w['word_training_mean'])/w['word_training_sd']
                memory+=k*np.exp((z*(x[7:9]+u[:,6:])).sum(1))[:,None]*np.sqrt(dose)
                total+=dose.sum(1);caps+=int(hit.sum())
        assert len(scores)==14 and np.isfinite(scores).all()
        rows.append(dict(draw=draw,policy=name,n=len(u),tests=14,cap_hits=caps,gain=(scores[-1]-scores[0]).tolist()))
        cell.s.update(step=i+1,examples=(i+1)*len(u),lineage='historical replay only')
        cell.poll(milestone=True)
    cell.finish(dict(pairs=438,means={m:float(np.mean([r['gain'] for r in rows if r['policy']==m])) for m in ['P0','P2']}))
