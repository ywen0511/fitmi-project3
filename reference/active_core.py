"""Exact train-only sensitivities for the subset of coefficients being estimated."""
import numpy as np
from numba import njit
from core import LOW,HIGH,value,likelihood

@njit(cache=True)
def evaluate(c,fields,starts,ends,dt,xo,xi,fo,fl,y,block):
    ne=len(starts);nf=len(fields);loss=np.zeros(ne);grad=np.zeros_like(c)
    for e in range(ne):
        first=starts[e];tau,ta=value(c[e,3],xo[first],LOW[3],HIGH[3]);q,qa=value(c[e,5],xo[first],LOW[5],HIGH[5]);rel=np.exp(c[e,6,0])**2
        m=0.;v=q*tau/2;dm=np.zeros(nf);dv=np.zeros(nf);g=np.zeros(nf)
        for j in range(nf):
            p,col=fields[j]
            if p==3:dv[j]=v*xo[first,col]*ta
            elif p==5:dv[j]=v*xo[first,col]*qa
        for i in range(starts[e],ends[e]):
            tau,ta=value(c[e,3],xi[i],LOW[3],HIGH[3]);q,qa=value(c[e,5],xi[i],LOW[5],HIGH[5]);phi=np.exp(-dt[i]/tau);w=q*tau*.5*(-np.expm1(-2*dt[i]/tau));oldm=m;oldv=v
            for j in range(nf):
                p,col=fields[j];dphi=0.;dw=0.
                if p==3:
                    dphi=phi*dt[i]/tau*xi[i,col]*ta;dw=(w-q*dt[i]*phi**2)*xi[i,col]*ta
                elif p==5:dw=w*xi[i,col]*qa
                dm[j]=phi*dm[j]+oldm*dphi;dv[j]=phi**2*dv[j]+2*phi*oldv*dphi+dw
            m=phi*oldm;v=phi**2*oldv+w
            if block[i]<0:continue
            b,ba=value(c[e,0],xo[i],LOW[0],HIGH[0]);D,Da=value(c[e,1],xo[i],LOW[1],HIGH[1]);kap,ka=value(c[e,2],xo[i],LOW[2],HIGH[2]);sigma,sa=value(c[e,4],xo[i],LOW[4],HIGH[4])
            mu=b+m+D*fo[i];s=v+sigma**2+rel*mu**2;r=y[i]-mu;loss[e]+=.5*(np.log(2*np.pi)+np.log(s)+r*r/s)
            dmu=dm.copy();ds=dv.copy()
            for j in range(nf):
                p,col=fields[j]
                if p==0:dmu[j]+=b*xo[i,col]*ba
                elif p==1:dmu[j]+=D*fo[i]*xo[i,col]*Da
                elif p==4:ds[j]+=2*sigma**2*xo[i,col]*sa
                ds[j]+=2*rel*mu*dmu[j]
                if p==6 and col==0:ds[j]+=2*rel*mu**2
                g[j]+=-r/s*dmu[j]+.5*(1/s-r*r/s**2)*ds[j]
            gain=v/s;oldv=v;m+=gain*r;v=(1-gain)*v
            for j in range(nf):
                dg=(dv[j]-gain*ds[j])/s;dm[j]+=dg*r-gain*dmu[j];dv[j]=(1-gain)*dv[j]-oldv*dg
            m+=kap*fl[i]
            for j in range(nf):
                p,col=fields[j]
                if p==2:dm[j]+=kap*fl[i]*xo[i,col]*ka
        for j in range(nf):
            p,col=fields[j];grad[e,p,col]=g[j]
    return loss,grad

def validate(p):
    fields=np.array(sorted({(j,k) for _,j,k,kind in p.spec if kind!='scale'}),dtype=np.int64);rng=np.random.default_rng(11092026);checks=[]
    assert np.all(p.base[:,7,:]==0) and np.all(p.pk[-1]<=0)
    for _ in range(3):
        c=p.coefficients(p.true+rng.normal(0,.003,size=p.dim));a=evaluate(c,fields,*p.pk);b=likelihood(c,*p.pk,p.pk[-1]==0,p.pk[-1]==0,True)
        le=float(abs(a[0]-b[0]).max());ge=max(float(abs(a[1][:,j,k]-b[1][:,j,k]).max()) for j,k in fields)
        assert le<1e-8 and ge<1e-7,(le,ge);checks.append(dict(loss_error=le,gradient_error=ge))
    return dict(passed=True,fields=fields.tolist(),checks=checks)
