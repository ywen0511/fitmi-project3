"""On-policy weekly scheduling. Latent simulator tensors never enter the actor."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .schedule import LIB,BETA,pr,draw
from .runtime import load
from .data import Cohort
from .grid import CFG


def observe(b,bt,w):
    return torch.cat([b[:,:,0]+b[:,:,10],b[:,:,2]*10,b[:,:,11].sqrt(),bt[:,None].log1p()/6,
                      torch.full_like(bt[:,None],w/24)],1)


class Policy(nn.Module):
    def __init__(self,recurrent,restricted):
        super().__init__()
        self.recurrent=recurrent
        self.restricted=restricted
        self.encoder=nn.Sequential(nn.Linear(32,96),nn.Tanh())
        if recurrent:self.gru=nn.GRU(96,96,batch_first=True)
        self.value=nn.Linear(96,1)
        self.actor=nn.Linear(96,8 if restricted else 70*62)
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        nn.init.zeros_(self.actor.bias)
    def forward(self,x,h=None):
        y=self.encoder(x)
        if self.recurrent:y,h=self.gru(y,h)
        logits=self.actor(y).flatten(0,1)
        if not self.restricted:
            logits=logits.reshape(-1,70,62)
            base=torch.arange(62,device=x.device).float()/3.2
            base[-1]=6
            logits=logits-base
        return logits,self.value(y).squeeze(-1),h


def choose(logits,restricted,mode='sample'):
    if restricted:
        token=logits.argmax(-1) if mode=='mode' else (logits-torch.empty_like(logits).exponential_().log()).argmax(-1)
        return torch.as_tensor(LIB,device=logits.device)[token],token
    noise=0 if mode=='mode' else torch.empty_like(logits).exponential_().log()
    score=logits-noise
    ids=torch.arange(62,device=logits.device)
    left=torch.full((len(logits),),180,device=logits.device)
    result=[]
    for j in range(70):
        if j%10==0:daily=torch.full_like(left,60)
        valid=(ids<=torch.minimum(left,daily)[:,None])|(ids==61)
        k=score[:,j].masked_fill(~valid,-torch.inf).argmax(-1)
        k=torch.where(left>0,k,0)
        result.append(k)
        left=torch.where(k==61,0,left-k)
        daily=daily-k
    tokens=torch.stack(result,1)
    return tokens.masked_fill(tokens==61,0).view(-1,7,10),tokens


def likelihood(logits,tokens,restricted):
    if restricted:
        dist=torch.distributions.Categorical(logits=logits,validate_args=False)
        return dist.log_prob(tokens),dist.entropy()
    spent=torch.where(tokens==61,180,tokens)
    left=180-spent.cumsum(1)+spent
    daily=60-spent.reshape(-1,7,10).cumsum(2).flatten(1)+spent
    ids=torch.arange(62,device=tokens.device)
    valid=(ids<=torch.minimum(left,daily)[:,:,None])|(ids==61)
    lp=F.log_softmax(logits.masked_fill(~valid,-1e9),-1)
    chosen=lp.gather(2,tokens[:,:,None]).squeeze(2)
    return (chosen*(left>0)).sum(1),(-(lp.exp()*lp).sum(2)*(left>0)).sum(1)


def act(policy,b,bt,w,hidden,restricted):
    with torch.no_grad():
        if '_net' not in policy:
            m=Policy(policy['recurrent'],restricted).float()
            m.load_state_dict(policy['weights'])
            policy['_net']=m.eval()
        features=observe(torch.tensor(b[None]).float(),torch.tensor([bt]).float(),w)
        logits,_,hidden=policy['_net'](features[:,None],hidden)
        return choose(logits,restricted,'mode')[0][0].numpy(),hidden


def cohort(d,e,pat,twin,validation=False,small=False):
    ids=e.val if validation else np.unique(e.origin)
    if small:ids=ids[:8]
    data=[]
    for i in ids:
        j=i if validation else 2000+int(np.flatnonzero(e.origin==i)[0])
        p,_,t=draw(pat,e,j)
        b,total,_=draw(twin,d,i)
        data.append(np.r_[p.ravel(),b.ravel(),total,t])
    return torch.tensor(np.array(data),dtype=torch.float32)


@torch.no_grad()
def rollout(net,pool,count,mean,sd,mode='sample'):
    training=mode=='sample'
    batch=pool[torch.randint(len(pool),(count,),device=pool.device)] if training else pool
    p,b,total,t=batch.split([240,240,1,1],1)
    p=p.reshape(-1,10,24).clone()
    b=b.reshape(-1,10,24).clone()
    total=total[:,0].clone()
    p[:,:,0]+=.2*p[:,:,4]*torch.randn_like(p[:,:,0])
    noise=torch.tensor(pr.NOISE,device=p.device,dtype=p.dtype)
    beta=torch.tensor(BETA,device=p.device,dtype=p.dtype)
    initial=p[:,:,0]+p[:,:,18]+p[:,:,19]
    h=None
    xs=[];actions=[];values=[];logs=[]
    errors=0
    for day in range(183):
        if day:
            for r in [p,b]:
                f=torch.exp(-1/r[:,:,3])
                var=(1-f.square())*r[:,:,5]*r[:,:,3]/2
                r[:,:,10]*=f
                r[:,:,11]=f.square()*r[:,:,11]+var
                if r is p:
                    r[:,:,10]+=var.sqrt()*torch.randn_like(f)
                    r[:,:,18:20]*=torch.exp(-1/r[:,:,12:14])
        level=p[:,:,0]+p[:,:,10]+p[:,:,18]+p[:,:,19]
        if day==182:break
        for test in ([True] if day%14==0 else [])+([False] if day<168 else []):
            if test:m=torch.full_like(level,.25)
            else:
                if day%7==0:
                    x=observe(b,total,day//7)
                    logits,v,h=net(x[:,None],h)
                    if mode=='random':logits=logits*0
                    a,tok=choose(logits,net.restricted,mode)
                    if mode=='equal':a[:]=3;a[:,6]=0
                    errors=errors+((a.sum((1,2))>180)|(a.sum(2)>60).any(1)|(a<0).any((1,2))).sum()
                    xs.append(x);actions.append(tok);values.append(v[:,0])
                    logs.append(likelihood(logits,tok,net.restricted)[0])
                m=a[:,day%7].float()
            level=p[:,:,0]+p[:,:,10]+p[:,:,18]+p[:,:,19]
            base=b[:,:,0]+b[:,:,10]
            for r,l in [(p,level),(b,base)]:
                ratio=60*m/r[:,:,9]
                u=(ratio*l).clamp(0,2.073)
                for _ in range(6):u=(ratio*(l+r[:,:,1]*u.pow(.3))).clamp(0,2.073)
                y=l+r[:,:,1]*u.pow(.3)
                if r is p:
                    obs=(15*(l+noise*torch.randn_like(y))).round().clamp_min(0)/15 if test else y+r[:,:,4]*torch.randn_like(y)
                else:
                    var=noise.square() if test else r[:,:,4].square()+(r[:,:,6]*y).square()
                    g=r[:,:,11]/(r[:,:,11]+var)*(m>0)
                    r[:,:,10]+=g*(obs-(l if test else y))
                    r[:,:,11]*=1-g
                    k=r[:,:,2]*torch.exp(r[:,:,7]*(total.log1p()[:,None]-mean[0])/sd[0]+r[:,:,8]*((day+t).log1p()-mean[1])/sd[1])
                    r[:,:,10]+=k.clamp(np.exp(-12),np.exp(1.5))*u.sqrt()
                    total+=u.sum(1)
            action=m.log1p()
            p[:,:,18]+=p[:,:,14]*action*(1+torch.tanh(p[:,:,16]*action+p[:,:,20]*(np.log(2.) if day and (test or day%14) else 0.)))
            p[:,:,19]+=p[:,:,15]*action.sqrt()*(1+torch.tanh(p[:,:,17]*action+p[:,:,21]*(day+t).log1p()/5))
    gain=(level-initial)@beta+float(pr.score(np.zeros(10),78)-pr.score(np.zeros(10),52))
    assert int(errors)==0 and torch.isfinite(gain).all()
    return [torch.stack(x,1) for x in (xs,actions,values,logs)]+[gain]


def update(net,opt,batch):
    x,tok,value,old,gain=batch
    advantage=gain[:,None]-value
    advantage=(advantage-advantage.mean())/advantage.std().clamp_min(1e-5)
    stats=[]
    for _ in range(3):
        for idx in torch.randperm(len(x),device=x.device).split(128):
            logits,v,_=net(x[idx])
            lp,ent=likelihood(logits,tok[idx].flatten(0,1),net.restricted)
            diff=lp.view_as(v)-old[idx]
            ratio=diff.exp()
            a=advantage[idx]
            loss=-torch.minimum(a*ratio,a*ratio.clamp(.8,1.2)).mean()
            mse=(v-gain[idx,None]).square().mean()
            obj=loss+.5*mse-.001*ent.mean()
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([(ratio-1-diff).mean(),ent.mean(),((ratio-1).abs()>.2).float().mean(),mse]).detach())
    return torch.stack(stats).mean(0).tolist()


def train(c,d,train_pool,val_pool,small=False):
    s=c.s
    restricted=c.job['settings']['restricted']
    recurrent=c.job['model']=='rppo'
    c.cuda()
    with torch.random.fork_rng(devices=[0]):
        net=Policy(recurrent,restricted).float().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    if 'net' in s:
        net.load_state_dict(s['net']);opt.load_state_dict(s['opt'])
    train_pool,val_pool=train_pool.cuda(),val_pool.cuda()
    mean,sd=[torch.tensor(v,dtype=torch.float32,device='cuda') for v in (d.mean,d.sd)]
    def validate(mode):
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(4101)
            return float(rollout(net,val_pool,len(val_pool),mean,sd,mode)[-1].mean())
    if not small and 'baseline' not in s:s['baseline']={k:validate(k) for k in ['random','equal']}
    size=8 if small else 1024
    while s.get('step',0)<(384 if small else 1000000):
        if not small and s.get('step',0)>=250000 and (restricted or s['curve'][-1][1]<=s['curve'][-2][1]):break
        batch=rollout(net,train_pool,size,mean,sd)
        stats=update(net,opt,batch)
        val=validate('mode')
        step=s.get('step',0)+size*24
        s.setdefault('curve',[]).append([step,val,*stats])
        best=val>s.get('best',-float('inf'))
        if best:
            s.update(best=val,selected=step,policy=dict(recurrent=recurrent,restricted=restricted,weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}))
        s.update(net=net.state_dict(),opt=opt.state_dict(),step=step,examples=step,lineage='training bootstrap environment with separately inferred P4C beliefs')
        c.poll(milestone=True,best=best)
    c.finish(dict(decisions=s['step'],validations=len(s['curve']),violations=0,best=s['best'],baseline=s.get('baseline',{})))


def run(c):
    d,e=Cohort(),Cohort('environment')
    patient=load('environment')['model']
    twin=load('fit-p4c-'+str(c.seed))['model']
    train(c,d,cohort(d,e,patient,twin),cohort(d,e,patient,twin,True))
