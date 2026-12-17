"""Reconstruct fold-local results from raw restored records without fitting."""
import json
import numpy as np
import torch
from p3 import protocol as pr
from p3.cohort import load as masks
from .grid import CFG,DIR,NEURAL
from .folds import cohort,authorize
from .verify import close,exact,path_score,Replay
from .runtime import load
from .rescore import check,score,agreement,expand
from .fixed import engine,PLANS
from .milestone import restored,checker,history,branch
from .probes import lock,support,groups

def fit(s,d,m,setting,session):
    model=s['model']
    check(model['id']==m and model['preproc']==d.preproc,'wrong model or preprocessing')
    if m in NEURAL:
        from .neural import net_for,matrix,sequence
        from .predict import predict
        check(model['setting']==setting,'different capacity')
        if m in (17,18):
            from .foldbank import restore
            d.bank=restore(s['fold_bank'],d)
        if m in (9,15):session.cuda()
        net=net_for(model,session.device)
        check(sum(p.numel() for p in net.parameters())==s['parameters'],'model size')
        check(s['selected']==min(s['curve'],key=lambda r:r[2])[0] and len(s['curve'])==s['epoch'],'best epoch')
        check(s['step']>0 and np.isfinite(s['curve']).all() and min(s['coverage'][k] for k in ['early','late'])>0,'coverage')
        x,task,ids,_=matrix(d,d.train[:5],setting[1])
        x=x[:16];task=task[:16]
        v=d.bank.x[d.bank.training(ids[:16],x)].to(session.device) if hasattr(d,'bank') else None
        loss,_,_=sequence(net,x.to(session.device),task.to(session.device),v)
        loss.backward()
        for name in ('query','event','transition'):
            check(sum(float(p.grad.norm()) for p in getattr(net,name).parameters() if p.grad is not None)>0,'disconnected module')
            for what in ('gradients','changes'):
                check(sum(a for k,a in s[what].items() if k.startswith(name+'.'))>0,'no training change')
        table=score(predict(net,d,d.val,True))
        for field,metric in [('objective','rmse'),('crps','crps')]:
            close(np.mean([table[h][metric] for h in ('1','5')]),s['metrics'][field],'validation prediction')
        return dict(epochs=s['epoch'],overfit=bool(s['overfit'][-1][2]<=.9*s['overfit'][0][2]),provisional=s['metrics']['provisional'])
    if m in (12,13,14):
        from p3.v1.dynamics import predictions
        check(len(s['starts'])==3 and np.isfinite(s['elbo']).all(),'missing starts')
        rows=list(predictions(model,d,d.val,draws=512))
        check(np.all(model['scale'].numpy()>0),'invalid posterior scale')
    elif m in (2,3,11):
        from .statistical import forecast
        check(model['setting']==setting,'changed statistical setting')
        rows=[v for i in d.val for v in forecast(model,d,i)]
    else:raise ValueError('unknown fold model')
    close(rows,s['rows'],'validation rows')
    table=score(rows)
    close(np.mean([table[h]['rmse'] for h in ('1','5')]),s['metrics']['objective'],'tuning metric')
    return dict(targets=len(rows))

@torch.no_grad()
def feedback(s,d,key,seed,session,expected,result,world=False):
    from .tracing import trace,fingerprint
    mask=d.val[masks()['in_a'][d.val]]
    ids,locked=lock(d,mask,seed)
    check(locked==expected==s['locked'] and ids==s['ids'],'wrong probe set')
    rows=[r for x in s['blocks'] for r in x['rows']]
    check([r['probe'] for r in rows]==ids,'probe order')
    verdict=checker(ids,rows,restored(key),locked)
    for name,value in verdict.items():check(result[name]==value,'feedback result')
    model=load(key,True)['model']
    twin=engine(session,d,model['id'],model)
    if hasattr(twin,'net') and not world:
        fresh=trace(twin,d,int(mask[0]),seed,session.poll)
        check(fingerprint(fresh)==fingerprint(s['transition_trace']),'module trace drift')
    count=0
    rates=support(d)
    for j,(w,k,people,keys,x,labels) in enumerate(groups(d,mask,seed)):
        saved=s['blocks'][j]
        check(saved['week']==w and saved['keys']==keys,'feedback seed')
        if not set(people)&set(np.r_[mask[[0,1,-1]],d.train[[0,1,-1]]]):continue
        base=history(twin,people,k,w,rates)
        for prefix in ('','private_','frozen_'):
            for level in ('low','high'):
                code=prefix+level
                v,data=branch(base,w,keys,x,rates,code)
                close(v,[r[code] for r in saved['rows']],'wrong response')
                for name in data:close(data[name],saved['details'][code][name],'decision trace')
                session.poll()
        count+=len(people)
    check(count>0,'missing repeated probes')
    return dict(repeated=count,gate=verdict)

def actions(a,t,space):
    from .policy import LIB
    raw=a.numpy()
    check(raw.ndim==4 and raw.shape[1:]==(24,7,10),'weeks')
    check((raw>=0).all() and (raw==np.floor(raw)).all(),'fractional minute')
    spent=raw.sum((2,3))
    check(raw.sum(3).max()<=60 and spent.max()<=180,'budget')
    if space!='free':check((spent==180).all(),'matched spend')
    if space=='library':
        check(t.shape==a.shape[:2] and t.min()>=0 and t.max()<8,'invalid plan ID')
        close(LIB[t.numpy()],raw,'library choice')
    else:
        tokens=t.numpy()
        check(tokens.shape==(*a.shape[:2],70) and np.isin(tokens,np.arange(62)).all(),'action token')
        stops=tokens==61
        check(space=='free' or not stops.any(),'unexpected stop')
        check(not ((np.cumsum(stops,axis=2)-stops>0)&(tokens!=0)).any(),'after stop')
        close(np.where(stops,0,tokens),raw.reshape(len(a),24,70),'minute decoding')
        check(not (stops&(np.cumsum(raw.reshape(len(a),24,70),axis=2)>=180)).any(),'stop after cap')
    return spent

def reward(batch,space):
    minutes=actions(batch['actions'],batch['tokens'],space)
    test=batch['tests'].double().numpy()
    check(test.shape==(len(minutes),14,10),'assessment dates')
    levels=np.stack([pr.score(test[:,j],52+2*j) for j in range(14)],1)
    close(np.diff(levels,axis=1),batch['rewards'],'terminal decomposition')
    close(levels[:,-1]-levels[:,0],batch['gain'],'return')
    info=batch['accounting']
    close(minutes.mean(),info['mean'],'training minutes')
    close(np.bincount(minutes.astype(int).ravel(),minlength=181),info['histogram'],'spending distribution')
    close((minutes==0).mean(),info['zero'],'zero weeks')
    count=np.unique(batch['actions'].reshape(-1,70).numpy(),axis=0,return_counts=True)[1]
    close(count.max()/minutes.size,info['modal'],'collapse')
    check(np.isfinite(batch['entropy'].numpy()).all(),'policy entropy')

def policy(k,s,j,session):
    from .policy import Actor,likelihood
    from .collect import streams,rollout
    from .ppo import bank,seed_stream
    r=j['settings'];stage=r['stage'];space=r['space'];method=r['method'];seed=j['seed']
    fold=r['fold']
    test=j['access']=='holdout'
    d=cohort('study',fold,test);e=cohort('environment',fold,test)
    if stage in ('fit','credit','prior'):
        c=CFG['ppo'];size=c['batch_patients']*24
        batches=s['batches'];num=len(batches)
        check(num>=50 and c['minimum']<=num*size<=c['max'],'policy minimum')
        exact([b['iteration'] for b in batches],range(1,num+1),'fresh batch IDs')
        expected=np.unique(e.origin)
        for b in batches:
            ids=np.random.default_rng([6103,seed,b['iteration']]).choice(expected,c['batch_patients'],replace=False)
            check(b['ids']==ids.tolist(),'training selection')
            actions(b['actions'],b['tokens'],space)
            close(b['reward'].sum(1),b['returns'],'training gain')
            check(b['stats'].shape==(12,6) and torch.isfinite(b['stats']).all(),'optimizer record')
        check(s['step']==num*12 and s['examples']==size*num,'optimizer count')
        for batch in [s['random'],s['parity'],*s['validation'].values()]:reward(batch,space)
        check([v['iteration'] for v in s['checks']]==list(range(2,num+1,2)),'validation schedule')
        curve=[]
        for v in s['checks']:
            curve.append(v['deterministic']['gain'])
        rolling=[(np.mean(curve[max(0,n-4):n+1]),2*(n+1)) for n in range(len(curve)) if 2*(n+1)*size>=c['minimum']]
        best=max(rolling,key=lambda pair:pair[0])
        check(s['selected']==best[1] and (num==c['max']//size or num-best[1]>=16),'post-minimum patience')
        close(best[0],s['best'],'rolling score')
        return dict(batches=num,decisions=num*size,updates=12*num)
    if stage=='parity':
        reward(s['trace'],space)
        check(len(s['trace']['trace'])==24 and len(s['trace']['actions'])==3,'parity paths')
        return dict(weeks=72)
    exact([p['rep'] for p in s['paths']],range(8),'policy replicates')
    for path in s['paths']:
        check(path['ids']==d.cases.tolist(),'policy patients')
        reward(path['batch'],space)
    close(torch.cat([p['batch']['gain'] for p in s['paths']]).mean(),s['metrics']['gain'],'policy result')
    model=load(f'f{fold}-s{seed}-t0-fit',True)['model']
    public=bank(model,d,d.cases,seed,session.poll)
    gen=load(f'f{fold}-world-primary',True)['model']
    world=engine(session,e,gen['id'],gen)
    net=Actor(method=='rppo',space).to(session.device).eval()
    if method in ('ppo','rppo'):net.load_state_dict(load(k.rsplit('-',1)[0]+'-fit',True)['policy'])
    for rep in CFG['analysis']['replay_reps']:
        z=world.f(streams(seed,d.cases,np.full(len(d.cases),rep)))
        batch=rollout(net,world,world.initial(d.cases),d,tuple(u.to(session.device) for u in public),z,
                  method if stage=='evaluate' else stage,seed_stream(session.device,4701,seed,rep),record=True,poll=session.poll)
        for field in ('actions','tokens','public','ess','events','tests','gain','rewards'):
            close(batch[field].cpu(),s['paths'][rep]['batch'][field],'policy replay '+field)
    return dict(replicates=8,people=len(d.cases),replayed=len(d.cases)*3)


def simulation(x):
    arr=x.double().numpy()
    check(arr.shape==(16,48,14,10),'simulation coverage')
    return pr.score(arr[:,:,13],78)-pr.score(arr[:,:,0],52)

def capability(s,d,e,twin,world,stage):
    from . import capabilities,diversity
    from .data import targets
    from .learning import prefix,next_visit,fixed_values
    rows=s['records']
    if stage=='learn':
        exact([(v['person'],v['axis'],v['limit']) for v in rows],[(int(i),axis,n) for i in d.cases
            for axis,cuts in [('observations',[0,5,10,20]),('weeks',[0,2,4,8])] for n in cuts],'prefix set')
        for v in rows:
            i=v['person'];axis=v['axis'];n=v['limit']
            idx=targets(d.rows[i],axis,n).get(1)
            check(v['eligible']==(idx is not None),'prefix eligibility')
            if idx is None:continue
            close(idx,v['indices'],'next visit')
            visit=d.rows[i][idx]
            close(visit[:,5],v['target'],'prefix target')
            q=v['reference'].numpy()
            for mode in ('frozen','state-only','updated'):
                r=v[mode]
                choice=int(r['plans'].argmax())
                close(q[choice],r['gain'],'prefix gain')
                close(q.max()-q[choice],r['regret'],'prefix regret')
                close(np.mean((visit[:,5]-r['prediction'].numpy())**2),r['mse'],'prefix error')
                if i in d.cases[[0,1,-1]]:
                    z=prefix(twin,i,axis,n,mode)
                    close(next_visit(z,i,mode,visit),r['prediction'],'prefix replay')
                    close(fixed_values(z,i,mode),r['plans'],'prefix decision')
        check(sum(v['eligible'] for v in rows)==s['metrics']['eligible']>0,'eligible prefix count')
        return dict(prefixes=len(rows))
    exact([v['person'] for v in rows],d.cases,'capability population')
    if stage=='explain':
        counts=[]
        for v in rows:
            i=v['person']
            a,b=v['twin'].numpy(),v['world'].numpy()
            close(capabilities.curves(twin,i),a,'model dose response')
            close(capabilities.curves(world,i),b,'world dose response')
            mask=abs(b)>1e-4;mask[:,[0,4]]=False
            counts.append((np.sum((a*b>0)&mask),mask.sum()))
            close(abs(abs(a[:,1:4])-abs(b[:,1:4])).mean(),v['metrics']['magnitude'],'effect size')
            close(((a[:,1:4]-b[:,1:4])**2).mean()**.5,v['metrics']['curve'],'dose curve')
            close(abs((a-b)[:,5:]-(a-b)[:,4:5]).mean(),v['metrics']['recovery'],'gap response')
        num,den=np.sum(counts,0)
        check(den==s['metrics']['eligible'] and den>0,'direction denominator')
        close(num/den,s['metrics']['direction'],'direction')
    elif stage in ('fixed','intervene'):
        left,right=np.triu_indices(48,1)
        results=[]
        from scipy.stats import spearmanr
        for v in rows:
            a=simulation(v['pred']);b=simulation(v['world'])
            close(a,v['scores'],'plan gain')
            close(b,v['reference'],'plan reference')
            x,y=a.mean(0),b.mean(0)
            choice=int(x.argmax())
            check(choice==v['metrics']['chosen'],'top choice')
            close(y.max()-y[choice],v['metrics']['regret'],'regret')
            close(np.mean(abs((x-y)[left]-(x-y)[right])),v['metrics']['contrast'],'plan contrast')
            if v['metrics']['rank'] is not None:close(spearmanr(x,y).statistic,v['metrics']['rank'],'rank')
            results.append(v['metrics'])
        for metric in ('regret','contrast','universal_regret','shuffled_regret'):
            close(np.mean([q[metric] for q in results]),s['metrics'][metric],'intervention summary')
    elif stage=='diverse':
        means=[]
        for v in rows:
            for mode in ('persistent','process','measured'):
                a,b=[v[q][mode].double().numpy() for q in ('twin','world')]
                check(a.shape==b.shape==(128,3,14,10) and np.isfinite(a+b).all(),'diversity coverage')
                data=v['simulated'][mode]
                for p in (.9,.95):
                    lo,hi=np.quantile(a,[(1-p)/2,(1+p)/2],axis=0)
                    close((hi-lo).mean((1,2)),data['width'+str(p)],'interval width')
                    close(((lo<=b)&(b<=hi)).mean((0,2,3)),data['coverage'+str(p)],'interval coverage')
                dev=np.mean([np.mean(abs(a-y),axis=(0,2,3)) for y in b],axis=0)
                within=np.mean([np.mean(abs(a-y),axis=(0,2,3)) for y in a],axis=0)
                close(dev-.5*within,data['crps'],'empirical CRPS')
            means.append(v['simulated']['measured']['crps'])
        close(np.mean(means),s['metrics']['simulated_crps'],'mean CRPS')
    else:raise ValueError('capability')
    return dict(records=len(rows),stage=stage)

def verify(k,s,j):
    from .scheduling import full,transform
    from . import forecast
    from .runtime import digest
    from .selection import receipt
    authorize(j)
    session=Replay();session.seed=j['seed']
    r=j['settings'];stage=r['stage'];fold=r['fold'];m=j['model']
    session.job=j
    torch.set_num_threads(2)
    if 'method' in r:return policy(k,s,j,session)
    if stage=='fit':
        if r.get('world')=='disjoint':
            parts={}
            for side in ('left','right'):
                d=cohort(side,fold)
                for i in (14,r['primary']):
                    tag=str(i)+'-'+side
                    parts[tag]=fit(s[tag],d,i,load('refit-'+str(i),True)['model'].get('setting'),session)
            return parts
        d=cohort('environment' if 'world' in r else 'study',fold)
        return fit(s,d,m,r['configuration'],session)
    if stage=='analysis':
        from .inference import compute
        recomputed=compute(fold)
        check(recomputed==s['metrics'],'paired analysis')
        return dict(contrasts=len(recomputed))
    test=j['access']=='holdout'
    d=cohort('study',fold,test)
    e=cohort('environment',fold,test)
    key=f"f{fold}-s{session.seed}-t{r['slot']}-fit"
    data=load(key,True)['model']
    check(data['preproc']==d.preproc and data['id']==m,'fold fit mismatch')
    if stage=='feedback':
        expected=json.loads((DIR/'fold_probes.lock').read_text())[str(fold)][str(session.seed)]
        verdict=feedback(s,d,key,session.seed,session,expected,s['metrics']['feedback'])
        if r['slot']==0 and session.seed==1701:
            expected=json.loads((DIR/'world_probes.lock').read_text())[str(fold)]
            for role in ('primary','alternate'):
                source=f'f{fold}-world-{role}'
                verdict[role]=feedback(s[source],e,source,3101,session,expected,s['metrics']['worlds'][role],True)
                paths=s['world_calibration'][role]
                a=np.stack([simulation(v['tests']).mean(0) for v in paths['paths']])
                check(len(a)>0 and int(a.mean(0).argmax())==paths['universal'],'universal fit')
        return verdict
    if stage in ('conditional','history','native','other-task'):
        from .evaluate import native,control
        session.finish=lambda result:session.s.update(metrics=result)
        if stage=='native':native(session,d,m)
        elif stage=='other-task':control(session,d,data,stage)
        else:forecast.run(session,d,data,stage)
        close(session.s['rows'],s['rows'],'reconstructed targets')
        if stage!='native':
            for group in ('test','A','common'):
                agreement(s['metrics'][group]['scores'],session.s['metrics'][group]['scores'])
                check(s['metrics'][group]['sizes']==session.s['metrics'][group]['sizes'],'mask sizes')
        else:agreement(session.s['metrics']['scores'],s['metrics']['scores'])
        return dict(events=len(s['rows']))
    if stage=='disjoint':
        pieces=load(f'f{fold}-world-disjoint',True)
        d=cohort('left',fold,True);e=cohort('right',fold,True)
        data=pieces[str(m)+'-left']['model']
        gen=pieces[str(r['primary'])+'-right']['model']
    else:gen=load(f'f{fold}-world-'+('alternate' if stage=='alternate' else 'primary'),True)['model']
    twin=engine(session,d,m,data)
    world=engine(session,e,gen['id'],gen)
    if stage in ('explain','intervene','fixed','learn','diverse'):
        return capability(s,d,e,twin,world,stage)
    if stage=='fork':
        from .fork import prepare,continue_path
        mask=d.val[masks()['in_a'][d.val]]
        ids,locked=lock(d,mask,session.seed)
        check([i for b in s['forks'] for i in b['ids']]==ids,'fork coverage')
        check(len(ids)==s['metrics']['probes'],'fork count')
        effects=[]
        for group,b in zip(groups(d,mask,session.seed),s['forks']):
            w,_,people,_,_,labels=group
            check(b['people']==people and labels==b['ids'] and b['week']==w,'wrong fork identity')
            repeat=bool(set(people)&set(np.r_[mask[[0,1,-1]],d.train[[0,1,-1]]]))
            if repeat:pre=prepare(twin,world,group,session.seed,support(d),session.poll)
            for mode in ('updated','frozen','shuffled'):
                for level in (0,2):
                    path=b[mode+str(level)]
                    exact([r['week'] for r in path['logs']],range(w,24),'fork week keys')
                    for a in path['minutes']:pr.validate(a.numpy(),integral=True)
                    for r in path['logs']:
                        start=7*r['week']
                        close(r['executed'],path['minutes'][:,start:start+7],'fork execution')
                    gain=pr.score(path['measurements'][-1]['private'].numpy(),78)-pr.score(b['prior'][0]['private'].numpy(),52)
                    close(gain,path['scores']['gain'],'fork gain')
                    if repeat:
                        new=continue_path(session,world,group,pre,support(d),mode,level)
                        close(new['minutes'],path['minutes'],'fork replay')
                        close(new['scores']['gain'],gain,'fork return')
            effects.extend((b['updated2']['scores']['gain']-b['updated0']['scores']['gain']).tolist())
        close(np.quantile(effects,[0,.25,.5,.75,1]),s['metrics']['effects'],'fork distribution')
        return dict(probes=len(ids))
    check(stage in ('updated','alternate','disjoint','frozen','shuffled','universal','state-only','population','cold',
                    'remove','permute','swap','timing','rest'),'unknown simulation')
    plan=None
    if stage=='universal':
        cal=load(f'f{fold}-s1701-t0-feedback',True)['world_calibration']
        plan=PLANS[cal['primary']['universal']]
    transform(twin,stage)
    keys=[];gain=[];samples=0
    for t in s['trajectories']:
        people=t['people'];rep=t['rep']
        keys.extend((i,rep) for i in people)
        check(t['seed']==session.seed,'wrong schedule seed')
        if plan is None:path_score(t,people,session.seed,rep)
        else:
            close(t['minutes'],np.tile(plan,(len(people),1,1)),'universal policy')
            close(pr.score(t['tests'][:,-1].numpy(),78)-pr.score(t['tests'][:,0].numpy(),52),t['scores']['gain'],'universal reward')
        gain.extend(t['scores']['gain'].tolist())
        if rep in CFG['analysis']['replay_reps'] and set(people)&set(d.cases[[0,1,-1]]):
            session.s={}
            replay=full(session,world,twin,people,rep,stage,plan)
            for field in ('minutes','tests'):close(t[field],replay[field],'full schedule replay')
            for a,b in zip(t['logs'],replay['logs']):
                for v,w in zip(a['rounds'],b['rounds']):close(v['values'],w['values'],'CEM values')
            samples+=len(people)
    exact(keys,[(int(i),rep) for i in d.cases for rep in range(8)],'pairing coverage')
    close(np.mean(gain),s['metrics']['gain'],'mean simulated return')
    check(samples>=9,'replay sample')
    return dict(paths=len(keys),repeated=samples)

