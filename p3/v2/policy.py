"""Trajectory PPO using weekly joint log probabilities. No private actor inputs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .grid import CFG
from .fixed import PLANS
from p3 import protocol as pr
LIB=PLANS[:8,:7].astype(int)

class Actor(nn.Module):
    def __init__(self,recurrent,space,prior='duration'):
        super().__init__()
        assert space in ('free','matched','library') and prior in ('duration','uniform')
        self.space=space
        self.recurrent=recurrent
        self.prior=prior
        self.encoder=nn.Sequential(nn.Linear(52,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh())
        if recurrent:self.memory=nn.GRU(96,96,batch_first=True)
        self.actor=nn.Linear(96,8 if space=='library' else 70*62)
        self.value=nn.Linear(96,1)
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        nn.init.zeros_(self.actor.bias)
        bias=torch.zeros(62)
        if prior=='duration':
            bias=-torch.arange(62).float()/3.2
            bias[61]=-6
        self.register_buffer('bias',bias)
    def forward(self,obs,state=None):
        y=self.encoder(obs)
        if self.recurrent:y,state=self.memory(y,state)
        logits=self.actor(y).flatten(0,1)
        if self.space!='library':logits=logits.view(-1,70,62)+self.bias
        return logits,self.value(y).squeeze(-1),state

def allowed(space,left,daily,j):
    ids=torch.arange(62,device=left.device)
    cap=torch.minimum(left,daily)
    if space=='matched':
        remaining=daily*(j%10!=9)+(6-j//10)*60
        lower=(left-remaining).clamp_min(0)
        return (ids<=cap[:,None])&(ids>=lower[:,None])
    return (ids<=cap[:,None])|((ids==61)&(left[:,None]>0))

def decode(logits,space,mode,rng):
    assert mode in ('sampled','deterministic')
    select=logits if mode=='deterministic' else logits-torch.empty_like(logits).exponential_(generator=rng).log()
    if space=='library':
        t=select.argmax(-1)
        return torch.as_tensor(LIB,device=t.device)[t],t
    left=torch.full((len(logits),),180,device=logits.device)
    tokens=[]
    for j in range(70):
        if j%10==0:daily=torch.full_like(left,60)
        mask=allowed(space,left,daily,j)
        a=select[:,j].masked_fill(~mask,-torch.inf).argmax(-1)
        tokens.append(a)
        left=torch.where(a==61,0,left-a)
        daily=torch.where(a==61,0,daily-a)
    t=torch.stack(tokens,1)
    return t.masked_fill(t==61,0).reshape(-1,7,10),t

def likelihood(logits,t,space):
    if space=='library':
        lp=logits.log_softmax(-1)
        return lp.gather(1,t[:,None]).squeeze(1),-(lp.exp()*lp).sum(-1)
    spent=torch.where(t==61,180,t)
    left=180-spent.cumsum(1)+spent
    daily=60-spent.reshape(-1,7,10).cumsum(2).flatten(1)+spent
    cap=torch.minimum(left,daily)
    ids=torch.arange(62,device=t.device)
    if space=='matched':
        j=torch.arange(70,device=t.device)
        remain=daily*(j%10!=9)+(6-j//10)*60
        valid=(ids<=cap[...,None])&(ids>=(left-remain).clamp_min(0)[...,None])
    else:valid=(ids<=cap[...,None])|(ids==61)
    valid=torch.where((left>0)[...,None],valid,ids==0)
    if not valid.gather(-1,t[...,None]).all():raise ValueError('invalid action or post-stop token')
    lp=logits.masked_fill(~valid,-torch.inf).log_softmax(-1)
    return lp.gather(-1,t[...,None]).squeeze(-1).sum(1),-(lp.exp()*lp.masked_fill(~valid,0)).sum((1,2))

def accounting(a,t,space):
    check=a.long()
    if not (torch.equal(a,check) and a.min()>=0 and a.sum(-1).max()<=60 and a.sum((-1,-2)).max()<=180):
        raise ValueError('weekly budget')
    if space!='free' and not (a.sum((-1,-2))==180).all():raise ValueError('matched spend')
    expected=torch.as_tensor(LIB,device=t.device)[t] if space=='library' else t.masked_fill(t==61,0).reshape_as(a)
    if not torch.equal(a,expected):raise ValueError('action mismatch')
    used=a.sum((-1,-2)).float()
    _,counts=torch.unique(check.reshape(-1,70),dim=0,return_counts=True)
    return dict(mean=float(used.mean()),zero=float((used==0).float().mean()),unused=float((180-used).mean()),
        histogram=torch.bincount(used.long().flatten(),minlength=181).tolist(),templates=len(counts),
        modal=float(counts.max()/used.numel()),mix=a.reshape(-1,7,10).sum((0,1)).tolist(),
        stop=float((t==61).any(-1).float().mean()) if space!='library' else 0.)

def improve(net,opt,batch,rng,credit):
    x,tok,previous,old=batch['public'],batch['tokens'],batch['predicted'],batch['logp']
    returns=batch['gain'][:,None].expand_as(old)
    if credit=='potential':returns=returns-batch['potential']
    else:assert credit=='terminal'
    adv=returns-previous
    adv=(adv-adv.mean())/adv.std().clamp_min(1e-6)
    stats=[]
    for _ in range(3):
        for ix in torch.randperm(len(x),device=x.device,generator=rng).split(32):
            logits,v,_=net(x[ix])
            lp,entropy=likelihood(logits,tok[ix].flatten(0,1),net.space)
            logratio=lp.view_as(v)-old[ix]
            ratio=logratio.exp()
            target=adv[ix]
            actor=-torch.minimum(ratio*target,ratio.clamp(.8,1.2)*target).mean()
            value=F.mse_loss(v,returns[ix])
            loss=actor+.5*value-.001*entropy.mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([(ratio-1-logratio).mean(),entropy.mean(),((ratio-1).abs()>.2).float().mean(),value,actor,norm]).detach())
    a=torch.stack(stats)
    if not torch.isfinite(a).all():raise ValueError('nonfinite policy update')
    return a
