"""Independent acceptance checks. Never use a training export as a recovered checkpoint."""
import json,os,time
from pathlib import Path
import numpy as np
import torch
from .grid import build,registered,CFG,DIR,RUN,ROOT,sha
from .runtime import load,digest,dump
from .rescore import check,score,agreement,corrected,expand
from .milestone import restored,checker
from .data import Cohort
from .planner import fixtures
from p3 import protocol as pr

def exact(a,b,name):
    check(len(a)==len(set(a)) and set(a)==set(b) and len(a)==len(b),name)

def close(a,b,name):
    a,b=map(np.asarray,(a,b))
    check(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all() and
          np.allclose(a,b,rtol=1e-6,atol=1e-7),name)

def path_score(t,people,seed,rep):
    exact(t['people'],people,'duplicate or missing patient')
    check(t['seed']==seed and t['rep']==rep,'wrong stream')
    a=t['minutes'].numpy()
    check(a.shape==(len(people),182,10),'action shape')
    for x in a:pr.validate(x,integral=True)
    exact([r['week'] for r in t['logs']],range(24),'week set')
    for w,log in enumerate(t['logs']):
        check(log['keys']==[[4101,seed,int(i),rep,w] for i in people],'wrong stream')
        rounds=log['rounds']
        check(len(rounds)==2,'planning budget')
        q=np.concatenate([r['values'].numpy() for r in rounds],1)
        plans=np.concatenate([r['plans'].numpy() for r in rounds],1)
        check(q.shape==(len(a),128) and np.isfinite(q).all(),'candidate count')
        choice=np.array([next(i for i,v in enumerate(row) if v>=max(row)-1e-7) for row in q])
        close(plans[np.arange(len(a)),choice,:7],a[:,7*w:7*w+7],'wrong executed choice')
        close(log['executed'],a[:,7*w:7*w+7],'wrong allocation')
    obs=t['observations']
    check([(r['day'],r['test']) for r in obs]==[(j,b) for j in range(183) for b in (True,False)
          if (b and j%14==0) or (not b and j<182)],'private clock')
    close(np.stack([r['private'] for r in obs if r['test']],1),t['tests'],'wrong trajectory')
    delta=(t['tests'][:,-1]-t['tests'][:,0]).numpy()
    w,beta=pr.weights('main')
    expected=np.sum(beta*delta/pr.SD,1)+w['zetaT']*np.log(79/53)/.9449
    close(expected,t['scores']['gain'],'falsified score')
    for kind in ['task','S1','S2']:
        factor=pr.gamma('main' if kind=='task' else kind)
        close(np.sum(beta*delta*factor/pr.SD,1),t['scores'][kind],'rescoring')

def milestone(s):
    from .loop import trajectory
    from .mechanism import Mechanism
    from .recurrent import Recurrent
    from .probes import lock
    torch.set_num_threads(3)
    d=Cohort('development');e=Cohort('devworld')
    keys=build()['milestone']['dependencies']
    check(s['metrics']['fixtures']==fixtures(),'fixture drift')
    env=Recurrent(load('development-4',True)['model'],e,'cpu',torch.float64)
    for key in keys:
        obj=s[key]
        ids,locked=lock(e if key=='development-4' else d)
        check(ids==obj['ids'] and locked==obj['locked']==json.loads((DIR/'development.lock').read_text())[
            'devworld' if key=='development-4' else 'development'],'probe identity')
        rows=[r for batch in obj['blocks'] for r in batch['rows']]
        check(ids==[r['probe'] for r in rows],'probe order')
        verdict=checker(ids,rows,restored(key),locked)
        check(verdict['passed'],'feedback cancellation')
        for field,value in verdict.items():check(s['metrics'][key][field]==value,'gate result')
        if key=='development-4':continue
        model=load(key,True)['model']
        twin=Mechanism(model,d) if key.endswith('14') else Recurrent(model,d,'cpu',torch.float64)
        people=list(map(int,d.val[[0,1,-1]]))
        record=obj['trajectory']
        path_score(record,people,1701,0)
        other=trajectory(env,twin,people)
        path_score(other,people,1701,0)
        for k in ('minutes','tests'):close(record[k],other[k],'trajectory replay')
        for u,v in zip(record['logs'],other['logs']):
            for a,b in zip(u['rounds'],v['rounds']):
                close(a['values'],b['values'],'planner replay')
                close(a['plans'],b['plans'],'candidate replay')
    return dict(trajectories=6,decisions=144,fixtures=3)

def diagnostic(s):
    d=Cohort('diagnostic')
    p,_=d.problem('P4C')
    from nuts_bridge import rank_diagnostics
    chains=torch.stack(s['chains']).numpy()
    check(chains.shape==(4,1500,23),'HMC coverage')
    stats=rank_diagnostics(chains[:,:,:-1])
    for name,v in stats.items():close(v,s['reference'][name],'convergence')
    close(stats['rhat'].max(),s['metrics']['max_rhat'],'Rhat')
    close(min(stats['bulk_ess'].min(),stats['tail_ess'].min()),s['metrics']['min_ess'],'ESS')
    return dict(parameters=22,chains=4)

def screen(key,s,j):
    from .statistical import forecast
    d=Cohort('panel')
    m=j['model']
    fit=load('refit-'+str(m),True)
    model=fit['model']
    check(model['id']==m and model['preproc']==d.preproc,'wrong fit')
    expected=corrected(d,s,True)
    if m in (1,2,3,11):rows=[r for i in d.val for r in forecast(model,d,i)]
    elif m in (12,13,14):
        from p3.v1.dynamics import predictions
        rows=list(predictions(model,d,d.val,draws=512))
    else:
        from .neural import net_for
        from .predict import predict
        device='cpu'
        if m in (9,15):
            from .devices import free
            from .selective import upstream
            if not free():raise RuntimeError('approved CUDA device required')
            os.environ['CUDA_VISIBLE_DEVICES']=free()[0]
            device='cuda'
        if m in (17,18):
            from .adapter import Bank
            d.bank=Bank(d,m,restored=True)
        torch.set_num_threads(2)
        rows=predict(net_for(model,device),d,d.val)
    actual=expand(d,rows,d.val,legacy=True)
    target=expand(d,s['rows'],d.val,legacy=True)
    close(np.asarray(actual)[:,:5],np.asarray(target)[:,:5],'wrong event')
    check(np.allclose(np.asarray(actual)[:,5:7],np.asarray(target)[:,5:7],rtol=1e-5,atol=1e-6),'forecast replay')
    return dict(events=len(actual),scores=expected)

def run(k):
    start=time.monotonic()
    job=registered()[k]
    base=Path(os.environ['V2_ROOT'])/'records'
    r=json.loads((base/(k+'.json')).read_text())
    check((base/(k+'.verified')).exists(),'not restored')
    file=restored(k)
    info=json.loads((file.parent/'provenance.json').read_text())
    check(info['job']==job and info['commit']==r['commit'],'wrong job or revision')
    s=load(k,True)
    kind=job['kind']
    if kind=='milestone':result=milestone(s)
    elif kind=="nuts":
        a=np.array(s["draws"])
        check(a.shape==(1500,25) and np.isfinite(a).all(),"NUTS draws")
        close(a[:,-1].sum(),s["metrics"]["divergences"],"divergences")
        close(a[:,-3].mean(),s["metrics"]["acceptance"],"acceptance")
        result=dict(samples=len(a))
    elif kind=="diagnostic":result=diagnostic(s)
    elif kind=='screen':result=screen(k,s,job)
    elif kind=='reference':
        rows=s['rows']
        exact([(r['policy'],r['draw']) for r in rows],[(m,j) for m in ('P0','P2') for j in [0,1999,3999]],'historical draw')
        for m in ('P0','P2'):
            g=np.array([r['gain'] for r in rows if r['policy']==m])
            check(g.shape==(3,146),'history mask')
            close(g.mean(),s['metrics']['means'][m],'historical mean')
        result=dict(pairs=438)
    elif kind=='audit':
        q=np.asarray([r['scores'] for r in s['rows']])
        check(q.shape==(199,32) and np.isfinite(q).all(),'audit rows')
        check(int(q.mean(0).argmax())==s['metrics']['plan'],'universal plan')
        result=dict(cases=len(q))
    elif kind=='decode':
        check(len(s['rows'])==len(s['gains'])==len(s['actions'])==24,'decode coverage')
        for row,g,a in zip(s['rows'],s['gains'],s['actions']):
            close(row['gain'],float(g.mean()),'policy score')
            check(a.shape==(199,24,7,10) and a.min()>=0 and a.sum(-1).max()<=60 and a.sum((2,3)).max()<=180,'policy allocations')
        result=dict(cases=24*199)
    else:raise ValueError('No numerical verification implemented for '+kind)
    check(bool(result),'empty verification')
    dump(base/(k+'.replayed'),dict(hash=digest(file),result=result,seconds=time.monotonic()-start,
            verifier=digest(Path(__file__)),run=RUN))
    print(k,'numerical reconstruction verified')
