"""Refresh only on revealed measurements. All imagined actions enter the learned transition."""
import numpy as np
import torch
from .native import Backbone
from .recurrent import Recurrent
from .data import split_rows
from .planner import digest

class Foundation(Recurrent):
    def __init__(self,c,model,d,ablation=None):
        self.name={17:'chronos',18:'qwen'}[model['id']]
        self.model=Backbone(c,self.name,d)
        self.c=c
        self.ablation=ablation
        super().__init__(model,d,c.device)
        self.stats=c.s.setdefault('backbone',dict(revision=self.model.revision,calls=0,seconds=0.,
                      examples=0,post_prefix=0,invalidations=0,identity=d.signature))
        self.bs=128 if model['id']==18 else 512

    @torch.no_grad()
    def fresh(self,series,online):
        if self.ablation=='remove':return self.f(np.zeros((len(series),256)))
        if self.ablation=='permute':series=[list(reversed(a)) for a in series]
        acc=[]
        for start in range(0,len(series),self.bs):
            group=series[start:start+self.bs]
            before=self.model.seconds
            v,_,_=self.model(group)
            self.stats['calls']+=1
            self.stats['examples']+=len(group)
            self.stats['seconds']+=self.model.seconds-before
            if online:
                self.stats['post_prefix']+=1
                self.stats['invalidations']+=len(group)
            acc.append(v)
        return torch.cat(acc)
    def prefix(self,i,idx,j):
        return self.vectors[self.keys[i,idx]][None]

    @torch.no_grad()
    def initial(self,people,axis='visits',k=5):
        series=[];self.keys={}
        buffer=np.full((len(people),10,16),-1.)
        for b,i in enumerate(people):
            a=split_rows(self.d.rows[i],axis,k)[0]
            hist=[[] for _ in range(20)]
            for idx,row in enumerate(a):
                if row[8]<0:continue
                task=int(row[1])
                hist[task].append(row[5])
                self.keys[i,idx]=len(series)
                series.append(hist[task][-16:])
            for col,j in enumerate(self.d.ids):
                if hist[j]:buffer[b,col,-len(hist[j][-16:]):]=hist[j][-16:]
        self.vectors=self.f([]) if not series else self.fresh(series,False)
        out=super().initial(people,axis,k)
        del self.vectors,self.keys
        return (*out,self.f(buffer))

    @torch.no_grad()
    def event(self,state,minutes,day,test=False,observed=None):
        buf=state[-1]
        v=None
        if observed is not None:
            mask=minutes>0
            buf=torch.where(mask[...,None],torch.cat([buf[:,:,1:],observed[...,None]],2),buf)
            rows=buf[mask].cpu().numpy()
            v=buf.new_zeros((*mask.shape,256))
            if len(rows):v[mask]=self.fresh([x[x>=0].tolist() for x in rows],True)
            v=v.flatten(0,1)
        nxt,mu,sd,dose=super().event(state[:-1],minutes,day,test,observed,v)
        return (*nxt,buf),mu,sd,dose
