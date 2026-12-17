"""Common public joint belief, private environment and action masks for all algorithms."""
import numpy as np
import torch
from p3.v1.schedule import values
from .fixed import engine
from .folds import cohort
from .runtime import load
from .loop import pack
from .policy import Actor,LIB,decode
from .ppo import Pool,train,seed_stream,bank,summary
from .collect import streams,rollout,parity
from .rescore import check

def decide(public,d,space,method,week,rng,poll):
    weight=public.logmass.softmax(1)
    base=(public.r*weight.unsqueeze(-1)).sum(1).cpu().numpy()
    total=(public.total*weight).sum(1).cpu().numpy()
    origin=public.origin.cpu().numpy()
    batch=len(base)
    device=weight.device
    horizon=min(24-week,2)
    restricted=space=='library'
    if method=='equal':
        t=torch.zeros(batch,dtype=torch.long,device=device)
        a=torch.as_tensor(LIB,device=device)[t]
        return a,t if restricted else a.flatten(1),[]
    assert method in ('cem','greedy')
    shape=(batch,horizon,8) if restricted else (batch,horizon,70,62)
    start=torch.ones(shape,device=device)
    if not restricted:
        start*=torch.exp(-torch.arange(62,device=device)/3.2)
        start[...,61]=.003
    logits=start.log()
    history=[]
    for turn in range(2 if method=='cem' else 1):
        z=logits[:,None].expand(batch,64,*shape[1:]).reshape(batch*64*horizon,*shape[2:])
        x,t=decode(z,space,'sampled',rng)
        x=x.view(batch,64,horizon,7,10);t=t.view(batch,64,horizon,*t.shape[1:])
        if restricted:
            # Include every library choice and all two-week pairs at the first iteration.
            if turn==0:
                t[:,:,0]=torch.arange(64,device=device)%8
                if horizon==2:t[:,:,1]=torch.arange(64,device=device)//8
                x=torch.as_tensor(LIB,device=device)[t]
            t[:,0]=0
        else:t[:,0]=torch.as_tensor(LIB[0].reshape(70),device=device)
        x[:,0]=torch.as_tensor(LIB[0],device=device)
        plans=x.reshape(batch,64,-1,10).double().cpu().numpy()
        scores=[]
        for j in range(batch):
            scores.append(values(np.pad(base[j],((0,0),(0,12))),float(total[j,0]),float(origin[j,0,0]),
                           d.mean,d.sd,7*week,plans[j],method=='greedy'))
            poll()
        score=np.stack(scores)
        check(np.isfinite(score).all(),'invalid imagined reward')
        history.append(dict(plans=x,tokens=t,values=torch.as_tensor(score,device=device)))
        elite=torch.as_tensor(np.argsort(-score,axis=1,kind='stable')[:,:8].copy(),device=device)
        selected=t[torch.arange(batch,device=device)[:,None],elite]
        counts=torch.nn.functional.one_hot(selected,shape[-1]).sum(1)
        logits=(.2*start+.8*counts).log()
    scores=torch.cat([h['values'] for h in history],1)
    win=(scores>=scores.amax(1,keepdim=True)-1.e-7).int().argmax(1)
    idx=torch.arange(batch,device=device)
    get=lambda k:torch.cat([h[k] for h in history],1)[idx,win,0]
    return get('plans'),get('tokens'),history

def prepare(c,model,d,people,label):
    table=c.s.setdefault('banks',{}).setdefault(label,[])
    for start in range(len(table)*16,len(people),16):
        subset=people[start:start+16]
        table.append(bank(model,d,subset,c.seed,c.poll))
        c.poll()
    return tuple(torch.cat(a,0) for a in zip(*table))

def run(c):
    r=c.job['settings'];fold=r['fold'];method=r['method'];mode=r['stage'];space=r['space']
    testing=c.job['access']=='holdout'
    d=cohort('study',fold,testing)
    e=cohort('environment',fold,testing)
    model=load(f'f{fold}-s{c.seed}-t0-fit',True)['model']
    g=load(f'f{fold}-world-primary',True)['model']
    check(model['preproc']==d.preproc and g['preproc']==e.preproc,'different transform')
    recurrent=method=='rppo'
    if not testing:
        development=np.unique(e.origin)
        b=prepare(c,model,d,development,'training') if mode!='parity' else None
        v=prepare(c,model,d,d.val,'validation')
        world=engine(c,e,g['id'],g)
        validation=Pool(c,world,d,e,d.val,v,True)
        if mode=='parity':
            net=restore(c,recurrent,space)
            _,p,b,z=validation.sample(0)
            subset=lambda xs:tuple(x[[0,1,-1]] for x in xs)
            batch=parity(net,world,subset(p),d,subset(b),z[[0,1,-1]],seed_stream(c.device,4701,c.seed,0))
            c.s.update(trace=pack(batch),examples=72,step=24)
            c.finish(summary(batch))
            return
        check(mode in ('fit','prior','credit'),'training stage')
        training=Pool(c,world,d,e,development,b,False)
        return train(c,training,validation,recurrent,space,'uniform' if mode=='prior' else 'duration',
                     'potential' if mode=='credit' else 'terminal')
    banked=prepare(c,model,d,d.cases,'test')
    world=engine(c,e,g['id'],g)
    net=restore(c,recurrent,space) if method in ('ppo','rppo') else Actor(False,space).to(c.device).eval()
    paths=c.s.setdefault('paths',[])
    for rep in range(len(paths),8):
        keys=np.full(len(d.cases),rep)
        z=world.f(streams(c.seed,d.cases,keys))
        private=world.initial(d.cases)
        b=tuple(t.to(c.device) for t in banked)
        rng=seed_stream(c.device,4701,c.seed,rep)
        strategy=method if mode=='evaluate' else mode
        trajectory=rollout(net,world,private,d,b,z,strategy,rng,record=True,poll=c.poll)
        paths.append(dict(ids=d.cases.tolist(),rep=rep,batch=pack(trajectory)))
        c.s.update(examples=len(paths)*len(d.cases)*24,step=len(paths))
        c.poll(milestone=True)
    c.finish(dict(method=method,mode=mode,space=space,replicates=len(paths),
                  gain=float(torch.cat([a['batch']['gain'] for a in paths]).mean()),
                  by_replicate=[summary(p['batch']) for p in paths]))

def restore(c,recurrent,space):
    key=c.job['id'].rsplit('-',1)[0]+'-fit'
    trained=load(key,True)
    check(trained['metrics']['space']==space and trained['metrics']['recurrent']==recurrent,'policy mismatch')
    net=Actor(recurrent,space).to(c.device)
    net.load_state_dict(trained['policy'])
    return net.eval()

