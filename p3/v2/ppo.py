"""Independent fresh collections, complete-trajectory gradients and post-minimum patience."""
from collections import deque
import math,time
import numpy as np
import torch
from .grid import CFG
from .policy import Actor,improve
from .loop import pack
from .collect import rollout,parity,streams
from .belief import particles

def seed_stream(device,*parts):
    key=int(np.random.SeedSequence(parts).generate_state(1,dtype=np.uint64)[0])
    return torch.Generator(device=device).manual_seed(key)

def bank(model,d,ids,seed,poll):
    result=[]
    for i in ids:
        result.append(particles(model,d,i,seed))
        poll()
    p,total,t=zip(*result)
    return torch.stack(p),torch.tensor(total,dtype=torch.float64),torch.tensor(t,dtype=torch.float64)

class Pool:
    def __init__(self,c,world,d,e,people,belief,validation):
        self.device=c.device;self.world=world
        self.d=d;self.ids=np.asarray(people);self.validation=validation
        self.bank=tuple(a.to(self.device) for a in belief)
        self.hidden=world.initial(self.ids if validation else
                  [2000+int(np.flatnonzero(e.origin==i)[0]) for i in self.ids])
        self.seed=c.seed
        self.poll=c.poll
    def sample(self,iteration):
        if self.validation:
            idx=np.arange(len(self.ids));reps=np.zeros(len(idx),int)
        else:
            rng=np.random.default_rng([6103,self.seed,iteration])
            idx=rng.choice(len(self.ids),CFG['ppo']['batch_patients'],replace=False)
            reps=np.full(len(idx),iteration)
        select=torch.as_tensor(idx,device=self.device)
        private=tuple(q.index_select(0,select) for q in self.hidden)
        public=tuple(q.index_select(0,select) for q in self.bank)
        noise=self.world.f(streams(self.seed,self.ids[idx],reps))
        return idx,private,public,noise

def generate(net,pool,iteration,mode):
    idx,p,b,z=pool.sample(iteration)
    rng=seed_stream(pool.device,4701,pool.seed,iteration)
    batch=rollout(net,pool.world,p,pool.d,b,z,mode,rng,poll=pool.poll)
    batch['ids']=pool.ids[idx].tolist()
    return batch

def summary(batch):
    return dict(batch['accounting'],gain=float(batch['gain'].mean()),entropy=float(batch['entropy'].mean()),
                ess=float(batch['ess'].mean()),min_ess=float(batch['ess'].min()))

def train(c,train,val,recurrent,space,prior='duration',credit='terminal'):
    cfg=CFG['ppo']
    s=c.s
    with torch.random.fork_rng(devices=[0] if c.device=='cuda' else []):
        torch.manual_seed(c.seed)
        net=Actor(recurrent,space,prior).to(c.device)
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    if 'weights' in s:
        net.load_state_dict(s['weights']);opt.load_state_dict(s['optimizer'])
    if 'parity' not in s:
        _,p,b,z=train.sample(0)
        # Replay each test in a separate matched patient sample. Bound trace RAM.
        subset=lambda a:tuple(v[:3] for v in a)
        s['parity']=pack(parity(net,train.world,subset(p),train.d,subset(b),z[:3],seed_stream(c.device,4701,c.seed,0)))
        s['random']=pack(generate(net,val,0,'random'))
        c.poll(milestone=True)
    size=cfg['weeks']*cfg['batch_patients']
    last=cfg['max']//size
    lower=max(cfg['min_batches'],math.ceil(cfg['minimum']/size))
    batches=s.setdefault('batches',[])
    checks=s.setdefault('checks',[])
    s.setdefault('step',0)
    s.setdefault('stale',0)
    for i in range(len(batches)+1,last+1):
        if s['stale']>=cfg['post_min_patience']:break
        net.train()
        batch=generate(net,train,i,'sampled')
        stats=improve(net,opt,batch,seed_stream(c.device,4702,c.seed,i),credit)
        batches.append(dict(iteration=i,ids=batch['ids'],diagnostics=summary(batch),stats=stats.cpu(),
                            actions=batch['actions'].cpu(),tokens=batch['tokens'].cpu(),returns=batch['gain'].cpu(),
                            old_logp=batch['logp'].cpu(),reward=batch['rewards'].cpu()))
        s.update(weights=net.state_dict(),optimizer=opt.state_dict(),examples=i*size,step=s['step']+len(stats))
        better=False
        if i%cfg['validation_every_batches']==0:
            net.eval()
            a=generate(net,val,0,'deterministic')
            b=generate(net,val,0,'sampled')
            checks.append(dict(iteration=i,deterministic=summary(a),sampled=summary(b)))
            rolling=float(np.mean([x['deterministic']['gain'] for x in checks[-cfg['rolling']:]]))
            s.setdefault('curve',[]).append([i,rolling,checks[-1]['sampled']['gain']])
            # Early validation monitors without consuming post-minimum patience.
            if i>=lower:
                better=rolling>s.get('best',-1e30)
                if better:
                    s.update(best=rolling,selected=i,stale=0,policy=pack(net.state_dict()),
                             validation=dict(deterministic=pack(a),sampled=pack(b)))
                else:s['stale']+=1
        c.poll(milestone=i%8==0,best=better)
    assert len(batches)>=lower and cfg['minimum']<=s['examples']<=cfg['max']
    picked=s['validation']['deterministic']
    x=picked['accounting']
    diagnosis=x['modal']>.95 or float(picked['gain'].mean())<=float(s['random']['gain'].mean())
    c.finish(dict(rounds=len(batches),weeks=s['examples'],updates=s['step'],prior=prior,credit=credit,
        selected=s['selected'],rolling=s['best'],provisional=s['stale']<cfg['post_min_patience'],
        diagnostic_needed=diagnosis,parameters=sum(p.numel() for p in net.parameters()),
        space=space,recurrent=recurrent,seconds=c.elapsed()))
