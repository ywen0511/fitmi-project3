"""Locked patient-balanced comparison and eligibility. No final fold outcomes."""
import json,os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .grid import RUN,CFG,DIR,NEURAL,expand,registered,sha
from .rescore import score,expand as membership,check
from .data import Cohort
from .runtime import load,digest
from .milestone import restored

def receipt(k):
    base=Path(os.environ['V2_ROOT'])/'records'
    file=base/(k+'.replayed')
    check(file.is_file(),'missing reconstruction '+k)
    r=json.loads(file.read_text())
    check(r['hash']==digest(restored(k)) and r['result'],'stale reconstruction')
    from .lateverify import code
    check(r['verifier']==code(k) and r['run']==RUN,'verifier revision changed')
    return r['result']

def ranks(table):
    x=np.asarray(table,float)
    check(np.isfinite(x).all() and len(x)>0,'invalid ranking input')
    return rankdata(x,method='average',axis=0)/len(x)

def pareto(x):
    return [i for i,a in enumerate(x) if not any(np.all(b<=a) and np.any(b<a) for b in x)]

def winners(rows):
    choices=[]
    for group in CFG['groups']:
        members=[i for i in group if rows[i]['eligible']]
        if not members:
            choices.append(None);continue
        values=np.array([rows[i]['axes'] for i in members])
        front=pareto(values)
        pct=ranks(values)
        for j,i in enumerate(members):
            rows[i].update(pareto=j in front,percentile=pct[j].tolist(),worst=float(pct[j].max()))
        def key(j):
            v=rows[members[j]]
            return v['worst'],v['crps'],v['seconds'],members[j]
        choices.append(members[min(front,key=key)])
    return choices

def world(rows):
    supported=[i for i in CFG['generator'] if rows[i]['eligible']]
    check(len(supported)>0,'no validated primary generator')
    order=ranks([rows[i]['generator'] for i in supported]).mean(1)
    for i,r in zip(supported,order):rows[i]['generator_rank']=float(r)
    ranked=sorted(supported,key=lambda i:(rows[i]['generator_rank'],rows[i]['table']['30']['rmse'],rows[i]['seconds'],i))
    return ranked

def components(t,rows,error):
    a=np.asarray(rows,float)
    check(len(a)>0 and np.isfinite(a).all() and set(t)=={'1','5','14','30'},'incomplete forecasts')
    def avg(metric,horizons):return float(np.mean([t[k][metric] for k in horizons]))
    visit=avg('rmse',['1','5']);calendar=avg('rmse',['14','30'])
    calibration=float(np.mean([abs(v['coverage90']-.9) for v in t.values()]))
    biases=[];spread=[]
    for i in np.unique(a[:,0]):
        b=a[a[:,0]==i]
        spread.append(abs(np.std(b[:,4])-np.sqrt(np.var(b[:,5])+np.mean(b[:,6]**2))))
        for low in (True,False):
            for short in (True,False):
                rows=b[((b[:,7]<=.5)==low)&((b[:,8]<=7)==short)]
                if len(rows):biases.append(abs(np.mean(rows[:,4]-rows[:,5])))
    return dict(axes=[visit,calendar,calibration,float(error)],crps=avg('crps',list(t)),
                generator=[visit,calendar,calibration,float(np.mean(spread)),float(np.mean(biases))])

def sensitivity(f,ref,universal):
    q=np.stack([r['scores'].numpy().mean(0) for r in f['plans']])
    check(q.shape==ref.shape==(51,48),'fixed plan pairing')
    chosen=q.argmax(1);idx=np.arange(len(q))
    shuffle=np.roll(chosen,np.random.default_rng(9101).integers(1,len(q)))
    optimum=ref.max(1)
    out=dict(universal=universal,modal=float(np.bincount(chosen,minlength=48).max()/len(q)),
             ties=int(((q.max(1)[:,None]-q<=1e-7).sum(1)>1).sum()))
    for name,k in [('personalized',chosen),('universal_plan',universal),('shuffled',shuffle)]:
        out[name]=float(np.mean(optimum-ref[idx,k]))
    return out

def run(c):
    receipt('milestone')
    d=Cohort('panel')
    world_data=load('fixed-4',True)['world']
    check(len(world_data)==115 and [v['person'] for v in world_data[64:]]==d.val.tolist(),'world mask')
    q=np.stack([v['scores'].numpy().mean(0) for v in world_data])
    universal=int(np.argmax(q[:64].mean(0)))
    rows={}
    evidence=json.loads((DIR/'architecture.json').read_text())
    for i in range(1,22):
        screen='screen-'+str(i)
        receipt(screen)
        data=load(screen,True)
        records=membership(d,data['rows'],d.val,legacy=True)
        fit='refit-'+str(i);rest=receipt(fit)
        reasons=[]
        configs=registered()[fit]['dependencies']
        for k in configs:
            result=receipt(k)
            if i in NEURAL:
                if not result['overfit']:reasons.append('small-batch fit '+k)
                if load(k,True)['metrics']['provisional']:reasons.append('provisional '+k)
        if i in (17,18):receipt('native-'+str(i))
        if i==1:reasons.append('forecast only')
        if i in (12,13,14,21) and not load('posterior',True)['metrics']['accepted']:reasons.append('unsupported posterior uncertainty')
        if i in NEURAL and not evidence[str(i)]['validated']:reasons.append(evidence[str(i)]['reason'])
        if i in NEURAL and not rest['overfit']:reasons.append('refit small-batch check')
        model=load(fit,True)
        if i==11 and not model['model']['converged']:reasons.append('OU optimizer')
        if i in (12,13,14) and not model['metrics']['converged']:reasons.append('ELBO convergence')
        row=dict(table=score(records),seconds=float(model['metrics']['seconds']))
        if i!=1:
            k='fixed-'+str(i)
            repeat=receipt(k)
            f=load(k,True)
            if not repeat['stable']:reasons.append('unstable simulation')
            elif not repeat['feedback']['passed']:reasons.append('feedback cancellation')
            row.update(components(row['table'],records,f['metrics']['mae']))
            row.update(sensitivity=sensitivity(f,q[64:],universal),feedback=f['metrics']['feedback'])
        row.update(eligible=not reasons,reasons=reasons)
        rows[i]=row
        c.s.update(panel=rows,step=i)
        c.poll()
    choices=winners(rows)
    generators=world(rows)
    c.s['expanded']=expand(choices)
    c.finish(dict(winners=choices,worlds=generators,rows=list(rows.values()),expanded=sha(c.s['expanded'])))
