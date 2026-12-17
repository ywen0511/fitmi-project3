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
    elif kind=='fixed':result=fixed(k,s,job)
    elif kind in ('development','inner','refit'):result=fit(k,s,job)
    elif kind=='native':result=native(k,s,job)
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

class Replay:
    def __init__(self):
        self.s={}
        self.device='cpu'
        self.start=time.monotonic()
    def cuda(self):
        from .devices import free
        if self.device=='cuda':return
        available=free()
        if not available:raise SystemExit(75)
        self.uid=os.environ['CUDA_VISIBLE_DEVICES']=available[0]
        self.device='cuda'
        self.last=0.
    def poll(self):
        from .devices import alone
        if time.monotonic()-self.start>13200:raise SystemExit(75)
        if self.device=='cuda' and time.monotonic()-self.last>2:
            self.last=time.monotonic()
            if not alone(self.uid):raise SystemExit(75)

def fixed(key,s,j):
    from .fixed import engine,simulated_truth,PLANS,mechanism_paths,simulate
    from .probes import groups,lock,support
    from .milestone import history,branch
    d=Cohort('panel')
    m=j['model']
    name='refit-'+str(m)
    model=load(name,True)['model']
    check(model['id']==m and model['preproc']==d.preproc,'source fit')
    exact([r['person'] for r in s['plans']],d.val,'plan cohort')
    diff=[]
    w,beta=pr.weights('main')
    for r in s['plans']:
        a=r['paths'].numpy()
        check(a.shape==(16,48,14,10) and np.isfinite(a).all(),'path axes')
        q=((a[:,:,13]-a[:,:,0])*beta/pr.SD).sum(2)+w['zetaT']*np.log(79/53)/.9449
        close(q,r['scores'],'wrong simulated gain')
        oracle=simulated_truth(d,r['person'])
        close(oracle,r['known'],'fixture drift')
        e=q.mean(0)-oracle
        diff.append(np.abs(e[:,None]-e[None,:]).sum()/(48*47))
    close(np.mean(diff),s['metrics']['mae'],'contrast error')
    check(s['metrics']['stable']==(max(float(v['paths'].abs().max()) for v in s['plans'])<=100),'stability mismatch')
    if not s['metrics']['stable']:return dict(cases=51,stable=False)
    ids,locked=lock(d)
    check(s['ids']==ids and locked==s['locked']==json.loads((DIR/'development.lock').read_text())['panel'],'probe digest')
    trace=[r for b in s['blocks'] for r in b['rows']]
    check([r['probe'] for r in trace]==ids,'ordered probes')
    verdict=checker(ids,trace,restored(name),locked)
    for k,v in verdict.items():check(s['metrics']['feedback'][k]==v,'wrong feedback assessment')
    f=Replay()
    twin=engine(f,d,m,model)
    rates=support(d)
    # First and last batch within every week and stratum. Never use stored model state.
    batches=list(groups(d))
    check(len(batches)==len(s['blocks']),'missing block')
    hits=0
    for n,(week,cut,people,keys,plans,labels) in enumerate(batches):
        record=s['blocks'][n]
        check(keys==record['keys'] and labels==[r['probe'] for r in record['rows']],'wrong locked key')
        if not any(i in people for i in d.val[[0,1,-1]]) and not any(i in people for i in d.train[[0,1,-1]]):continue
        with torch.no_grad():base=history(twin,people,cut,week,rates)
        for prefix in ('','private_','frozen_'):
            for level in ('low','high'):
                code=prefix+level
                y,result=branch(base,week,keys,plans,rates,code)
                close(y,[r[code] for r in record['rows']],'contrast replay')
                for field in ['state','actions','winners','second']:
                    close(result[field],record['details'][code][field],'behavioral replay')
                f.poll()
        hits+=len(labels)
    check(hits>0,'no repeated probes')
    return dict(cases=len(d.val),stable=True,repeated=hits,feedback=verdict)

def fit(key,s,j):
    from .grid import NEURAL
    from .statistical import forecast
    from .neural import net_for,matrix,sequence
    from .predict import predict
    m=j['model'];kind=j['kind']
    role='panel' if kind=='refit' else ('devworld' if m==4 else 'development') if kind=='development' else 'inner'
    d=Cohort(role)
    model=s['model']
    check(model['id']==m and model['preproc']==d.preproc,'cohort or model')
    torch.set_num_threads(2)
    refit=kind=='refit'
    cases=d.train[:5] if refit else d.val
    result={}
    if refit:
        entries=[load(dep,True)['metrics'] for dep in j['dependencies']]
        choice=min(range(len(entries)),key=lambda i:tuple(entries[i][k] for k in ('objective','crps','seconds')))
        if m in (1,2,3,11):
            from .grid import registry
            check(choice==s['selected'] and model['setting']==registry()[m-1]['settings'][choice],'statistical configuration')
        else:check(choice==s['config'],'configuration')
    if m in NEURAL:
        if m in (17,18):
            from .adapter import Bank
            d.bank=Bank(d,m,True)
        session=Replay()
        if m in (9,15):session.cuda()
        net=net_for(model,session.device)
        check(s['parameters']==sum(p.numel() for p in net.parameters()),'model size')
        check(s['coverage']['late']>0 and s['coverage']['early']>0,'missing coverage')
        check(s['step']>0 and len(s['curve'])==s['epoch'] and np.isfinite(s['curve']).all(),'learning curve')
        check(s['selected']==min(s['curve'],key=lambda x:x[2])[0],'wrong checkpoint')
        data,task,keys,meta=matrix(d,d.train[:5],model['setting'][1])
        data=data[:16];task=task[:16]
        vectors=None
        if hasattr(d,'bank'):vectors=d.bank.x[d.bank.training(keys[:16],data)].to(session.device)
        loss,_,_=sequence(net,data.to(session.device),task.to(session.device),vectors)
        loss.backward()
        for prefix in ('query','event','transition'):
            params=list(getattr(net,prefix).parameters())
            check(sum(float(p.grad.norm()) for p in params if p.grad is not None)>0,'missing gradient')
            for field in ('gradients','changes'):
                check(sum(v for k,v in s[field].items() if k.startswith(prefix+'.'))>0,'missing training update')
        result['loss']=float(loss.detach())
        if not refit:
            table=score(predict(net,d,cases,True))
            close(np.mean([table[h]['rmse'] for h in ['1','5']]),s['metrics']['objective'],'validation objective')
            close(np.mean([table[h]['crps'] for h in ['1','5']]),s['metrics']['crps'],'validation CRPS')
        result['overfit']=bool(s['overfit'][-1][2]<=(1-CFG['neural']['relative_overfit_reduction'])*s['overfit'][0][2])
        result['updated_modules']=3
    else:
        if m in (12,13,14):
            from p3.v1.dynamics import predictions
            rows=list(predictions(model,d,cases,draws=512))
            check(np.isfinite(s['elbo']).all() and np.all(model['scale'].numpy()>0),'variational fit')
        elif m in (1,2,3,11):rows=[r for i in cases for r in forecast(model,d,i)]
        else:raise ValueError('unknown fit')
        table=score(rows)
        if not refit:
            close(rows,s['rows'],'inner forecast')
            close(np.mean([table[h]['rmse'] for h in ['1','5']]),s['metrics']['objective'],'selection score')
        result['targets']=len(rows)
    return result

def native(key,s,j):
    from .native import Backbone,inputs
    m=j['model']
    name={17:'chronos',18:'qwen'}[m]
    d=Cohort('panel');table=inputs(d)
    group=s['panel']
    check(group['keys']==list(table) and group['split']==d.signature,'native keys')
    expected=score(s['rows'])
    agreement(expected,s['metrics']['native_next_task'])
    replay=Replay()
    backbone=Backbone(replay,name,d)
    v=torch.cat(group['vectors']);y=torch.cat(group['pred'])
    count=0
    for pos in [0,len(table)//2,len(table)-1]:
        start=(pos//backbone_size(m))*backbone_size(m)
        ids=group['keys'][start:start+backbone_size(m)]
        features,mu,sd=backbone([table[i] for i in ids])
        close(torch.stack((mu,sd),1).cpu(),y[start:start+len(ids)],'native prediction')
        close(features.half().cpu(),v[start:start+len(ids)],'native feature')
        count+=len(ids)
    return dict(calls=3,examples=count)

def backbone_size(m):return 128 if m==18 else 512
