"""Two-state null generator with a correctly updated heteroscedastic filter.

At each reference tau, split jump and process-noise weights so that total jump,
instantaneous process variance, stationary memory variance and integrated
impulse-response area match the one-state reference. Different time constants retain genuinely
two-state temporal structure. No practice/time modulation of kappa is added.
"""
import numpy as np
from numba import njit
from core import LOW,HIGH,value

@njit(cache=True)
def components(tau,fast_factor,slow_factor,single_state):
    if single_state:return tau,tau,1.
    tf=min(np.exp(HIGH[3]),max(np.exp(LOW[3]),fast_factor*tau))
    ts=min(np.exp(HIGH[3]),max(np.exp(LOW[3]),slow_factor*tau))
    if ts-tf<1e-12:return tau,tau,1.
    weight=(ts-tau)/(ts-tf)
    return tf,ts,weight

@njit(cache=True)
def simulate_two(coef,starts,ends,dt,xo,xi,fo,fl,block,state_noise,obs_noise,initial_noise,fast_factor=.2,slow_factor=5.,single_state=False):
    y=np.zeros(len(block));latent=np.zeros(len(block));prediction=np.zeros(len(block));variance=np.zeros(len(block))
    for e in range(len(starts)):
        first=starts[e];tau,_=value(coef[e,3],xo[first],LOW[3],HIGH[3]);q,_=value(coef[e,5],xo[first],LOW[5],HIGH[5]);tf,ts,w=components(tau,fast_factor,slow_factor,single_state)
        vf=q*w*tf/2;vs=q*(1-w)*ts/2;cross=0.;zf=np.sqrt(vf)*initial_noise[e,0];zs=np.sqrt(vs)*initial_noise[e,1];mf=0.;ms=0.;relative=np.exp(coef[e,6,0])
        for i in range(starts[e],ends[e]):
            tau,_=value(coef[e,3],xi[i],LOW[3],HIGH[3]);q,_=value(coef[e,5],xi[i],LOW[5],HIGH[5]);tf,ts,w=components(tau,fast_factor,slow_factor,single_state)
            pf=np.exp(-dt[i]/tf);ps=np.exp(-dt[i]/ts);qf=q*w*tf/2*(-np.expm1(-2*dt[i]/tf));qs=q*(1-w)*ts/2*(-np.expm1(-2*dt[i]/ts))
            zf=pf*zf+np.sqrt(qf)*state_noise[i,0];zs=ps*zs+np.sqrt(qs)*state_noise[i,1];mf*=pf;ms*=ps;vf=pf*pf*vf+qf;vs=ps*ps*vs+qs;cross*=pf*ps;latent[i]=zf+zs
            if block[i]<0:continue
            b,_=value(coef[e,0],xo[i],LOW[0],HIGH[0]);D,_=value(coef[e,1],xo[i],LOW[1],HIGH[1]);kap,_=value(coef[e,2],xo[i],LOW[2],HIGH[2]);sig,_=value(coef[e,4],xo[i],LOW[4],HIGH[4])
            pred=b+mf+ms+D*fo[i];obs=sig*sig+(relative*pred)**2;s=vf+vs+2*cross+obs
            y[i]=b+zf+zs+D*fo[i]+np.sqrt(obs)*obs_noise[i];prediction[i]=pred;variance[i]=s
            cf=vf+cross;cs=vs+cross;res=y[i]-pred;mf+=cf/s*res;ms+=cs/s*res;vf-=cf*cf/s;vs-=cs*cs/s;cross-=cf*cs/s
            # Jump occurs after observing performance. The reference-tau values
            # at this session determine the two jump weights.
            tau,_=value(coef[e,3],xo[i],LOW[3],HIGH[3]);_,_,w=components(tau,fast_factor,slow_factor,single_state)
            jf=kap*w*fl[i];js=kap*(1-w)*fl[i];zf+=jf;zs+=js;mf+=jf;ms+=js
    return y,latent,prediction,variance
