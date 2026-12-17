"""Read-only V1 diagnosis. Never expose V1 fits to the V2 model registry."""
import json,os,time
from pathlib import Path
import numpy as np
from p3.v1.runtime import load
from p3.v1.schedule import draw,values,sample,LIB
from p3.v1.data import Cohort,split_rows
from p3.v1.capability import intervention
from p3.v1.dynamics import event
from p3.v1.grid import CFG as OLD

def old(k):return load(k,restored=True)

def allocation(a):
    a=np.asarray(a).reshape(-1,7,10)
    minutes=a.sum((1,2))
    mix=a.sum((0,1))
    _,counts=np.unique(a.reshape(len(a),-1),return_counts=True,axis=0)
    lib=(a[:,None]==LIB[None]).all((2,3)).mean(0)
    return dict(weeks=len(a),minutes=float(minutes.mean()),unused=float((180-minutes).mean()),
        quantiles=np.quantile(minutes,[0,.25,.5,.75,1]).tolist(),zero=float((minutes==0).mean()),
        tasks=mix.tolist(),distinct=len(counts),modal=float(counts.max()/len(a)),library=lib.tolist())

def cancellation(d,i,model):
    r,total,t=draw(model,d,i)
    x=sample(np.random.default_rng([4101,int(i)]).random((64,2,70)),np.broadcast_to(np.r_[np.exp(-np.arange(61)/3.2),.003],(2,70,62)).copy()).reshape(64,14,10)
    def result(y,update):
        q=r.copy()
        u=event(q[0],180.,1.,total,t+1,d.mean,d.sd,0.,y if update else np.nan)[3]
        return values(q,total+u,t+1,d.mean,d.sd,0,x,False)
    low,high=result(.2,True),result(1.2,True)
    frozen=result(.2,False)-result(1.2,False)
    responsive=(high+x[:,0,0]*.01)-low
    return dict(span=float(np.ptp(high-low)),shift=float((high-low).mean()),frozen=float(np.ptp(frozen)),responsive=float(np.ptp(responsive)),low=low.tolist(),high=high.tolist())


def run(c):
    d,e=Cohort(),Cohort('environment')
    s=c.s
    if 'policies' not in s:
        s['policies']={}
        for space in ['policy','library']:
            for m in ['ppo','rppo']:
                for seed in OLD['training']:
                    k=f'{space}-{m}-{seed}'
                    x=old('train-'+k)
                    s['policies'][k]=dict(**allocation([r['actions'] for r in old(k)['rows']]),
                        updates=len(x['curve']),entropy=[v[3] for v in x['curve']],stop='not recorded in V1 evaluation')
        s['cancellation']=[cancellation(d,i,old('fit-gru-1701')['model']) for i in d.val[:16]]
        s['resources']=[]
        base=Path(os.environ['UCB_PROJ_ENV']).parent
        for p in sorted((base/'records-r1').glob('*.json')):
            r=json.loads(p.read_text())
            q=base/'restored'/(OLD['run']+'-'+p.stem)/'jobs/0/provenance.json'
            meta=json.loads(q.read_text())
            s['resources'].append([p.stem,r['attempt'],r['elapsed'],meta['seconds'],meta['gpu_hours'],meta['gpu_peak'],meta['examples'],meta['steps']])
        assert len(s['resources'])==250
        c.poll(milestone=True)
    patient=old('environment')['model']
    rows=s.setdefault('rows',[])
    for i in d.val[len(rows):]:
        a=split_rows(e.rows[i])[0]
        scores=intervention(patient,e,a,5101+int(i)*100+5)
        rows.append(dict(person=int(i),scores=scores.tolist()))
        s.update(step=len(rows),examples=len(rows)*512)
        c.poll(milestone=len(rows)%25==0)
    universal=int(np.argmax(np.mean([r['scores'] for r in rows],0)))
    summary={}
    for m in OLD['twins']:
        records=[old('intervene-'+m+'-'+str(seed))['rows'] for seed in OLD['training']]
        ref=np.array([r['reference'] for r in records[0]])
        pred=np.array([[r['predicted'] for r in rr] for rr in records])
        assert ref.shape==(30,32) and np.isfinite(pred).all()
        opt=ref.max(1)
        ties=opt[:,None]-ref<=1e-7
        hist=np.bincount(ref.argmax(1),minlength=32)
        def regret(p):return float((opt-ref[np.arange(30),p]).mean())
        shuffled=np.roll(pred,np.random.default_rng(7101).integers(1,30),axis=1)
        summary[m]=dict(winners=hist.tolist(),modal=float(hist.max()/30),ties=int((ties.sum(1)>1).sum()),
            regret=regret(pred.argmax(2)),universal=regret(universal),shuffled=regret(shuffled.argmax(2)))
    s['diagnosis']=summary
    c.finish(dict(models=len(summary),validation=len(rows),plan=universal,maximum_span=max(r['span'] for r in s['cancellation']),
                  retries=sum(x[1]-1 for x in s['resources']),telemetry='unverified'))
