"""Finite posterior integration for the P4C algorithm comparison.

Use the same joint particles in every policy. Prefix conditioning is applied once.
Each observation contributes one predictive density to each particle.
"""
import torch
import numpy as np
from p3 import protocol as pr
from p3.study import history
from .grid import CFG
from .data import split_rows
from .posterior import condition,perturb

def particles(model,d,person,seed):
    prefix=split_rows(d.rows[person])[0]
    p,_,sigma=condition(model,d,prefix)
    rng=np.random.default_rng([8701,seed,int(person)])
    post=[]
    for _ in range(CFG['vi']['samples']):
        sample=perturb(model,p,sigma,rng)
        _,state,total,t=history(prefix,sample,len(prefix),d.mean,d.sd)
        post.append(state[d.ids])
    return torch.from_numpy(np.stack(post)),float(total),float(t)

def dose(minutes,level,direct,scale):
    ratio=minutes*60/scale
    lo=torch.zeros_like(level)
    hi=torch.full_like(level,2.073)
    for _ in range(24):
        z=(lo+hi)*.5
        small=(level+direct*z.pow(.3))*ratio>z
        lo,hi=torch.where(small,z,lo),torch.where(small,hi,z)
    u=torch.where(ratio*(level+direct*(2.073**.3))>=2.073,2.073,(lo+hi)*.5)
    return torch.where((minutes>0)&(level>0),u,0.)

class Joint:
    def __init__(self,d,bank,mode='updated'):
        self.r,self.total,self.origin=bank
        self.mode=mode
        self.mean=self.r.new_tensor(d.mean)
        self.sd=self.r.new_tensor(d.sd)
        self.noise=self.r.new_tensor(pr.NOISE)
        self.total=self.total[:,None,None].expand(-1,self.r.size(1),1).clone()
        self.origin=self.origin[:,None,None]
        self.logmass=torch.zeros_like(self.total)
        self.last=0
    def assimilate(self,a,day,test,observed):
        b,d,k,tau,noise,q,rho,practice,time,scale,x,var=self.r.unbind(-1)
        phi=(-(day-self.last)/tau).exp()
        self.last=day
        x=x*phi
        var=phi.square()*var+(1-phi.square())*q*tau*.5
        level=b+x
        m=a[:,None,:]
        u=dose(m,level,d,scale)
        mu=level if test else level+d*u.pow(.3)
        v=var+(self.noise.square() if test else noise.square()+(rho*mu).square())
        if observed is not None and self.mode!='frozen':
            error=observed[:,None,:]-mu
            if self.mode=='updated':
                nll=.5*(v.log()+error.square()/v)
                self.logmass=self.logmass-(nll*(m>0)).sum(2,keepdim=True)
            gain=(var/v)*(m>0)
            x=x+gain*error
            var=var*(1-gain)
        z1=(self.total.log1p()-self.mean[0])/self.sd[0]
        z2=((self.origin+day).log1p()-self.mean[1])/self.sd[1]
        rate=(k*(practice*z1+time*z2).exp()).clamp(np.exp(-12),np.exp(1.5))
        self.r=torch.cat([self.r[:,:,:,:10],(x+rate*u.sqrt()).unsqueeze(-1),var.unsqueeze(-1)],-1)
        self.total=self.total+u.sum(2,keepdim=True)
    def summary(self,week):
        w=self.logmass.softmax(1)
        b,d,k,tau,noise,q,rho,practice,time,scale,x,var=self.r.unbind(-1)
        avg=lambda a:(w*a).sum(1)
        level=avg(b+x)
        std=avg(var+(b+x-level[:,None]).square()).clamp_min(0).sqrt()
        obs=torch.cat([level,avg(k)*10,std,avg(practice),avg(time),avg(self.total).log1p()/6,
                       torch.full_like(level[:,:1],week/24)],1)
        ess=1/w.square().sum(1)
        return obs.float(),ess
    def clone(self):
        import copy
        return copy.copy(self)
