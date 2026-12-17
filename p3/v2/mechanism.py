"""Joint patient mode with one likelihood contribution per revealed measurement."""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from p3 import protocol as pr
from p3.study import history,dose
from p3.v1.schedule import values
from .data import split_rows

@njit(cache=True)
def forward(z,base,rows,events,ids,mean,sd,noise,scale):
    p=base.copy()
    for j in range(20):
        for k in range(6):p[j,k]*=np.exp(z[k])
        for k in range(6,len(z)):p[j,k+1]+=z[k]
        p[j,11]=p[j,3]*p[j,5]*.5
    out,state,total,t=history(rows,p,len(rows),mean,sd)
    loss=.5*np.sum((z/scale)**2)
    for row,pair in zip(rows,out):
        if row[8]>=0:loss+=np.log(pair[1])+.5*((row[5]-pair[0])/pair[1])**2
    last=0.
    for a in events:
        day=a[0];test=a[1]>0;lag=total
        for i in range(10):
            j=ids[i];r=state[j]
            phi=np.exp(-(day-last)/r[3])
            r[10]*=phi
            r[11]=phi**2*r[11]+(1-phi**2)*r[5]*r[3]/2
            sec=a[2+i]*60
            if sec==0:continue
            y=a[12+i]
            level=r[0]+r[10]
            u=dose(sec,level,r[1],r[9])
            mu=level if test else level+r[1]*u**.3
            variance=r[11]+(noise[i]**2 if test else r[4]**2+(r[6]*mu)**2)
            if np.isfinite(y):
                loss+=.5*(np.log(variance)+(y-mu)**2/variance)
                gain=r[11]/variance
                r[10]+=gain*(y-mu)
                r[11]*=1-gain
            k=r[2]*np.exp(r[7]*(np.log1p(lag)-mean[0])/sd[0]+r[8]*(np.log1p(t+day)-mean[1])/sd[1])
            r[10]+=min(np.exp(1.5),max(np.exp(-12.),k))*np.sqrt(u)
            total+=u
        last=day
    return loss,state[ids],total,t


class Mechanism:
    def __init__(self,model,d):
        self.model=model
        self.d=d
        self.scale=model['scale'].numpy()
    def update(self,i,events,axis='visits',k=5,initial=None,state_only=False):
        d=self.d;m=self.model
        rows=split_rows(d.rows[i],axis,k)[0]
        base=m['base'].numpy().copy()
        valid=rows[rows[:,8]>=0]
        avg=(valid[:,10:12]-m['center'].numpy()).sum(0)/(len(valid)+10)
        base[:,2]*=np.exp(avg@m['between'].numpy())
        a=np.asarray(events,float).reshape(-1,22)
        args=base,rows,a,d.ids,d.mean,d.sd,pr.NOISE,self.scale
        z=np.zeros_like(self.scale) if initial is None else initial.copy()
        if not state_only and (len(valid) or len(a)):
            result=minimize(lambda x:forward(x,*args)[0],z,method='L-BFGS-B',
                            bounds=[(-4*s,4*s) for s in self.scale],options={'maxiter':100,'maxls':40})
            if not np.isfinite(result.fun):raise ValueError('joint mode')
            z=result.x
            status=int(result.status)
        else:status=0
        loss,state,total,t=forward(z,*args)
        return np.pad(state,((0,0),(0,10))),total,t,z,status,loss
    def values(self,belief,x,week):
        return np.stack([values(b,total,t,self.d.mean,self.d.sd,week*7,plans,False)
            for (b,total,t,*_),plans in zip(belief,x)])+float(pr.score(np.zeros(10),78))
