"""CPU-only observation-driven heteroscedastic OU model and exact sensitivities."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT/'cache'))
import numpy as np
import torch
from numba import njit

NAMES=('b','D','kappa','tau','sigma_abs','q')
LOW=np.array([-8.,-12.,-12.,np.log(.25),-8.,-16.])
HIGH=np.array([3.,2.,1.5,np.log(3000.),1.,0.])
FEATURES={'M0':[0], 'M3':[0,3], 'M4':[0,1,3]}

@njit(cache=True)
def value(row,x,lo,hi):
    raw=0.
    for k in range(len(x)): raw+=row[k]*x[k]
    return np.exp(min(hi,max(lo,raw))), lo<raw<hi

@njit(cache=True)
def likelihood(coef,starts,ends,dt,xo,xi,fo,fl,y,block,score,correct,with_grad=True):
    ne,npar,nc=coef.shape; dim=npar*nc
    losses=np.zeros(ne); grad=np.zeros_like(coef)
    pred=np.zeros(len(y)); variance=np.zeros(len(y)); bounds=np.zeros((ne,6),np.int64)
    for e in range(ne):
        first=starts[e]
        tau,ta=value(coef[e,3],xo[first],LOW[3],HIGH[3])
        q,qa=value(coef[e,5],xo[first],LOW[5],HIGH[5])
        relative=np.exp(coef[e,6,0]); eta=coef[e,7,0]
        m=0.; v=q*tau/2.; dm=np.zeros(dim); dv=np.zeros(dim)
        if with_grad:
            for k in range(nc):
                dv[3*nc+k]=v*xo[first,k]*ta
                dv[5*nc+k]=v*xo[first,k]*qa
        for i in range(starts[e],ends[e]):
            tau,ta=value(coef[e,3],xi[i],LOW[3],HIGH[3])
            q,qa=value(coef[e,5],xi[i],LOW[5],HIGH[5])
            gap=dt[i]; phi=np.exp(-gap/tau); om=-np.expm1(-2*gap/tau)
            # Optional q-scale control: conditional pre-interval baseline+memory
            # relative to 1 reps/s. Uses no present/future outcome, no direct-dose
            # term. eta is a variance-intensity exponent, not an SD exponent.
            bb,bba=value(coef[e,0],xi[i],LOW[0],HIGH[0])
            level=bb+m; safe=max(.05,abs(level)); ll=np.log(safe)
            raw=eta*ll; active_scale=(-5.<raw<5.)
            factor=np.exp(min(5.,max(-5.,raw)))
            w=q*tau*.5*om*factor
            oldm=m; oldv=v
            if with_grad:
                dlevel=dm.copy()
                for k in range(nc): dlevel[k]+=bb*xi[i,k]*bba
                for z in range(dim):
                    extra=w*eta*dlevel[z]/level if abs(level)>.05 and active_scale else 0.
                    dm[z]*=phi; dv[z]=phi*phi*dv[z]+extra
                dv[7*nc]+=w*ll*active_scale
                for k in range(nc):
                    dphi=phi*gap/tau*xi[i,k]*ta
                    dw=(w-q*factor*gap*phi*phi)*xi[i,k]*ta
                    dm[3*nc+k]+=oldm*dphi
                    dv[3*nc+k]+=2*phi*oldv*dphi+dw
                    dv[5*nc+k]+=w*xi[i,k]*qa
            m=phi*oldm; v=phi*phi*oldv+w
            if block[i]<0: continue
            b,ba=value(coef[e,0],xo[i],LOW[0],HIGH[0])
            D,Da=value(coef[e,1],xo[i],LOW[1],HIGH[1])
            kap,ka=value(coef[e,2],xo[i],LOW[2],HIGH[2])
            sigma,sa=value(coef[e,4],xo[i],LOW[4],HIGH[4])
            for z,active in enumerate((ba,Da,ka,ta,sa,qa)):
                if not active: bounds[e,z]+=1
            mu=b+m+D*fo[i]; obs=sigma*sigma+(relative*mu)**2
            s=v+obs; r=y[i]-mu; pred[i]=mu; variance[i]=s
            if with_grad:
                dmu=dm.copy(); ds=dv.copy()
                for k in range(nc):
                    dmu[k]+=b*xo[i,k]*ba
                    dmu[nc+k]+=D*fo[i]*xo[i,k]*Da
                    ds[4*nc+k]+=2*sigma*sigma*xo[i,k]*sa
                for z in range(dim): ds[z]+=2*relative*relative*mu*dmu[z]
                ds[6*nc]+=2*(relative*mu)**2
            if score[i]:
                losses[e]+=.5*(np.log(2*np.pi)+np.log(s)+r*r/s)
                if with_grad:
                    for z in range(dim):
                        grad[e,z//nc,z%nc]+=-r/s*dmu[z]+.5*(1/s-r*r/(s*s))*ds[z]
            if correct[i]:
                gain=v/s; oldv=v; m+=gain*r; v=(1-gain)*v
                if with_grad:
                    for z in range(dim):
                        dg=(dv[z]-gain*ds[z])/s
                        dm[z]+=dg*r-gain*dmu[z]
                        dv[z]=(1-gain)*dv[z]-oldv*dg
            m+=kap*fl[i]
            if with_grad:
                for k in range(nc): dm[2*nc+k]+=kap*fl[i]*xo[i,k]*ka
    return losses,grad,pred,variance,bounds

def pack(eps,model='M0',training=False):
    cols=FEATURES[model]; starts=[];ends=[]
    arrays={k:[] for k in ('dt','xo','xi','fo','fl','y','block')}; offset=0
    for e in eps:
        n=np.flatnonzero(e['block']==0)[-1]+1 if training else len(e['t'])
        starts.append(offset);ends.append(offset+n);offset+=n
        for k in ('dt','y','block'): arrays[k].append(e[k][:n])
        arrays['xo'].append(e['xo'][:n,cols]); arrays['xi'].append(e['xi'][:n,cols])
        arrays['fo'].append(e['u'][:n]**.3); arrays['fl'].append(e['u'][:n]**.5)
    return (np.array(starts,np.int64),np.array(ends,np.int64),
            *[np.ascontiguousarray(np.concatenate(arrays[k])) for k in arrays])

class FastLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,coef,packed):
        block=packed[-1]
        loss,grad,*_=likelihood(coef.detach().numpy(),*packed,block==0,block==0,True)
        ctx.save_for_backward(torch.from_numpy(grad))
        return torch.from_numpy(loss)
    @staticmethod
    def backward(ctx,g): return g[:,None,None]*ctx.saved_tensors[0],None

def torch_reference(coef,pk,score,correct):
    """Independent automatic differentiation, intentionally slow."""
    starts,ends,dt,xo,xi,fo,fl,y,block=pk
    xo=torch.as_tensor(xo);xi=torch.as_tensor(xi)
    lo=torch.as_tensor(LOW);hi=torch.as_tensor(HIGH)
    losses=[]; predictions=[];variances=[]
    for e,(start,end) in enumerate(zip(starts,ends)):
        p=torch.exp(torch.clamp(coef[e,:6]@xo[start],lo,hi))
        m=coef.new_zeros(());v=p[5]*p[3]/2;loss=coef.new_zeros(())
        rel=coef[e,6,0].exp();eta=coef[e,7,0]
        for i in range(start,end):
            ip=torch.exp(torch.clamp(coef[e,:6]@xi[i],lo,hi))
            factor=torch.exp(torch.clamp(eta*torch.log(torch.clamp(torch.abs(ip[0]+m),min=.05)),-5,5))
            phi=torch.exp(-dt[i]/ip[3])
            m=phi*m;v=phi**2*v+ip[5]*factor*ip[3]/2*(-torch.expm1(-2*dt[i]/ip[3]))
            if block[i]<0:
                predictions.append(m*0);variances.append(v*0);continue
            p=torch.exp(torch.clamp(coef[e,:6]@xo[i],lo,hi))
            mu=p[0]+m+p[1]*fo[i];s=v+p[4]**2+(rel*mu)**2;r=y[i]-mu
            predictions.append(mu);variances.append(s)
            if score[i]:loss=loss+.5*(np.log(2*np.pi)+torch.log(s)+r*r/s)
            if correct[i]:gain=v/s;m=m+gain*r;v=(1-gain)*v
            m=m+p[2]*fl[i]
        losses.append(loss)
    return torch.stack(losses),torch.stack(predictions),torch.stack(variances)

@njit(cache=True)
def simulate(coef,starts,ends,dt,xo,xi,fo,fl,block,state_noise,obs_noise,initial_noise):
    """Matches conditional-mean-dependent R, including the generator's filter."""
    y=np.zeros(len(block));state=np.zeros(len(block))
    for e in range(len(starts)):
        f=starts[e];tau,_=value(coef[e,3],xo[f],LOW[3],HIGH[3]);q,_=value(coef[e,5],xo[f],LOW[5],HIGH[5])
        z=np.sqrt(q*tau/2)*initial_noise[e];m=0.;v=q*tau/2
        rel=np.exp(coef[e,6,0]);eta=coef[e,7,0]
        for i in range(starts[e],ends[e]):
            tau,_=value(coef[e,3],xi[i],LOW[3],HIGH[3]);q,_=value(coef[e,5],xi[i],LOW[5],HIGH[5])
            bmid,_=value(coef[e,0],xi[i],LOW[0],HIGH[0])
            factor=np.exp(min(5.,max(-5.,eta*np.log(max(.05,abs(bmid+m))))))
            phi=np.exp(-dt[i]/tau);w=q*factor*tau/2*(-np.expm1(-2*dt[i]/tau))
            z=phi*z+np.sqrt(w)*state_noise[i];m=phi*m;v=phi*phi*v+w
            state[i]=z
            if block[i]>=0:
                b,_=value(coef[e,0],xo[i],LOW[0],HIGH[0]);D,_=value(coef[e,1],xo[i],LOW[1],HIGH[1])
                k,_=value(coef[e,2],xo[i],LOW[2],HIGH[2]);sig,_=value(coef[e,4],xo[i],LOW[4],HIGH[4])
                pred=b+m+D*fo[i];obs=sig*sig+(rel*pred)**2
                y[i]=b+z+D*fo[i]+np.sqrt(obs)*obs_noise[i]
                gain=v/(v+obs);m+=gain*(y[i]-pred);v=(1-gain)*v
                z+=k*fl[i];m+=k*fl[i]
    return y,state
