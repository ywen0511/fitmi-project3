"""Stateful neural simulation. Simultaneous sets share pre-visit exposure."""
import torch
import numpy as np
from .neural import net_for
from .data import split_rows
from .planner import EQUAL
from p3 import protocol as pr


class Recurrent:
    def __init__(self,model,d,device,precision=torch.float32):
        self.precision=precision
        self.net=net_for(model,device).to(precision)
        self.d=d
        self.device=device
        self.ids=torch.as_tensor(d.ids,device=device)
        self.scale=self.f(d.scale[d.ids])
        self.equal=self.f(EQUAL)
        self.beta=torch.tensor(pr.weights('main')[1]/pr.SD,device=device,dtype=torch.float64)
        self.sigma=self.f(pr.NOISE)
    def f(self,value):return torch.as_tensor(value,device=self.device,dtype=self.precision)
    @torch.no_grad()
    def initial(self,people,axis='visits',k=5):
        all_states=[]
        for i in people:
            a=split_rows(self.d.rows[i],axis,k)[0]
            rows=self.f(a[:,[1,2,3,4,5,6,7,8,12]])
            state=self.net.zero(torch.arange(20,device=self.device))
            when=self.f(np.zeros(20))
            hist=self.f(0.);count=self.f(0.)
            for idx,row in enumerate(a):
                if row[8]<0:continue
                j=int(row[1])
                r=rows[idx:idx+1]
                section=tuple(x[j:j+1] for x in state)
                yes=r[:,0]>=0
                prior=a[(a[:,2]<row[2])&(a[:,8]>=0)]
                cross=self.f([prior[:,5].sum()/(len(prior)+5)])
                nxt,_,_=self.net.advance(section,r[:,0].long(),r[:,5]/60,r[:,2]-when[j],r[:,2],r[:,6],r[:,8],cross,r[:,4],yes,~yes,yes,self.prefix(i,idx,j) if hasattr(self,"prefix") else None)
                for old,new in zip(state,nxt):old[j]=new[0]
                when[j]=r[0,2];hist+=r[0,4];count+=1
            t=float(a[-1,3]) if len(a) else 0.
            day=float(a[-1,12]) if len(a) else 0.
            all_states.append((*[x[self.ids] for x in state],self.f(a[:,4].sum()),self.f(t),self.f(day),hist,count,self.f(t)-when[self.ids]))
        return tuple(torch.stack(items) for items in zip(*all_states))
    def event(self,state,minutes,day,test=False,observed=None,representation=None):
        *latent,total,origin,dow,hist,count,dt=state
        b=len(total)
        flat=lambda a:a.reshape(b*10,*a.shape[2:])
        broadcast=lambda a:a[:,None].expand(-1,10).reshape(-1)
        task=self.ids.repeat(b)
        clock=broadcast(origin+day)
        cross=broadcast(hist/(count+5))
        rest=minutes==0
        visible=~rest if observed is not None else torch.zeros_like(rest)
        y=torch.zeros_like(minutes) if observed is None else observed
        args=(tuple(flat(v) for v in latent),task,flat(minutes),flat(dt),clock,broadcast(total),broadcast((dow+day)%7),cross,flat(y),flat(visible),flat(rest),torch.ones_like(task,dtype=torch.bool))
        if test:
            peek=list(args);peek[2]=torch.zeros_like(task,dtype=minutes.dtype)
            peek[8]=torch.zeros_like(peek[8]);peek[9]=torch.zeros_like(peek[9])
            _,base,_=self.net.advance(*peek)
        new,mu,sd=self.net.advance(*args,backbone=representation)
        mu=mu.view(b,10)
        y_actual=mu if observed is None else observed
        uptake=(minutes*60*y_actual/self.scale).clamp(0,2.073)
        new_total=total+uptake.sum(1)
        rates=(y_actual*(~rest)).sum(1)
        next_state=(*[q.reshape(b,10,*q.shape[1:]) for q in new],new_total,origin,dow,hist+rates,count+(~rest).sum(1),
                    torch.zeros_like(dt) if test else torch.ones_like(dt))
        return next_state,base.reshape(b,10) if test else mu,sd.view(b,10),uptake
    @torch.no_grad()
    def values(self,state,x,week):
        # State at decision includes this week's assessment, if scheduled.
        a=self.f(x).flatten(0,1)
        current=tuple(v.repeat_interleave(x.shape[1],dim=0) for v in state)
        start=7*week
        tests=torch.full_like(a[:,0],.25)
        for day in range(start,182):
            if day%14==0 and day!=start:current=self.event(current,tests,day,True)[0]
            u=a[:,day-start] if day-start<a.shape[1] else self.equal[day].expand(len(a),-1)
            current=self.event(current,u,day)[0]
        endpoint=self.event(current,tests,182,True)[1]
        return (endpoint.double()@self.beta+float(pr.score(np.zeros(10),78))).reshape(-1,x.shape[1]).cpu().numpy()
