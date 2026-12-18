"""Array-backed causal statistical simulation with patient-specific sufficient statistics."""
import numpy as np
import torch
from p3 import protocol as pr
from .data import split_rows
from .statistical import predict,vector
from .recurrent import Recurrent

class Statistical:
    values=Recurrent.values
    def __init__(self,model,d):
        self.m=model;self.d=d
        self.pop=model['pop'].numpy()[d.ids]
        self.beta=self.f(pr.weights('main')[1]/pr.SD)
        self.equal=self.f(pr.fixed('P2'))
        self.scale=d.scale[d.ids]
        self.design=np.eye(20)[d.ids]
        self.sd=model['sd'].numpy()[d.ids]
        self.precision=torch.float64
    def f(self,a):return torch.as_tensor(a,dtype=torch.float64)
    def initial(self,people,axis='visits',k=5):
        states=[]
        for person in people:
            a=split_rows(self.d.rows[person],axis,k)[0]
            last,when,num,total=np.zeros((4,20))
            hist=np.zeros(2)
            stats=np.array([max(1,self.m['setting']),0.,max(1,self.m['setting']),0.,0.])
            for v in np.unique(a[:,2]):
                pending=np.zeros(2)
                for r in a[(a[:,2]==v)&(a[:,8]>=0)]:
                    j=int(r[1])
                    pop=self.m['pop'].numpy()
                    if self.m['id']==2:
                        x=np.array(vector(j,last,when,num,total,hist,r[7],r[3],r[6],r[12],pop))
                        err=r[5]-predict(self.m,x[None])[0];u=x[4]
                        stats+=[1,u,u*u,err,u*err]
                    pending+=[r[5]-pop[j],1]
                    last[j]=r[5];when[j]=r[3];num[j]+=1;total[j]+=r[5]
                hist+=pending
            states.append((np.stack([last,when,num,total])[:,self.d.ids],hist,stats,
                           np.array([a[:,4].sum(),a[-1,3] if len(a) else 0,a[-1,12] if len(a) else 0])))
        return tuple(self.f(np.stack(x)) for x in zip(*states))
    def event(self,state,minutes,day,test=False,observed=None):
        (mem,hist,stats,base)=[s.numpy() for s in state]
        minutes=minutes.numpy()
        b=len(mem);m=self.m
        last,when,num,total=mem.transpose(1,0,2)
        prior,start,dow=base.T
        clock=start[:,None]+day
        seen=num>0
        lag=np.where(seen,last,self.pop)
        within=(total+5*self.pop)/(num+5)
        between=hist[:,0:1]/(hist[:,1:2]+10)
        gap=np.maximum(0,clock-when)
        loggap=np.log1p(gap)
        def inference(action):
            duration=np.log1p(action)
            if m['id']==11:
                center=self.pop+between*m['between']+(within-self.pop)*m['personal']
                y=center+(lag-center)*np.exp(-gap/m['tau'])*seen+m['action']*duration
                return y,y
            features=np.stack(np.broadcast_arrays(1.,lag,seen,loggap,duration,np.log1p(prior[:,None]),
                np.log1p(clock),((dow[:,None]+day)%7)/6,between,within,self.pop,lag-within,within-self.pop,
                duration*(lag-self.pop),loggap*(lag-self.pop),duration*between),2)
            x=np.concatenate([features,np.broadcast_to(self.design,(b,10,20))],2)
            if m["id"]==3 and b>=64:
                from .tree_inference import evaluate
                raw=evaluate(x.reshape(-1,36),m).reshape(b,10)
            else:raw=predict(m,x.reshape(-1,36)).reshape(b,10)
            if m['id']!=2:return raw,raw
            a,c,d,e,f=stats.T
            det=a*d-c*c
            return raw+((d*e-c*f)/det)[:,None]+duration*((a*f-c*e)/det)[:,None],raw
        mu,raw=inference(minutes)
        level=inference(np.zeros_like(minutes))[0] if test else mu
        sd=np.broadcast_to(self.sd,mu.shape).copy()
        if m['id']==11:sd=np.sqrt(m['noise']**2+m['diffusion']**2*(1-np.exp(-2*gap/m['tau'])*seen))
        actual=mu if observed is None else observed.numpy()
        active=minutes>0
        if m['id']==2 and observed is not None:
            err=(actual-raw)*active
            u=np.log1p(minutes)
            stats=stats+np.stack([v.sum(1) for v in (active,u,u*u,err,err*u)],1)
        shift=np.stack([((actual-self.pop)*active).sum(1),active.sum(1)],1)
        uptake=np.clip(actual*minutes*60/self.scale,0.,2.073)
        new=np.stack([np.where(active,actual,last),np.where(active,clock,when),num+active,total+actual*active],1)
        return tuple(map(self.f,(new,hist+shift,stats,np.stack([prior+uptake.sum(1),start,dow],1)))),self.f(level),self.f(sd),self.f(uptake)
