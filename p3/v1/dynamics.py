"""Task states. Conditional actions are in seconds. Outcomes never define future actions."""
import numpy as np
from numba import njit
from p3.study import dose,history
from p3 import protocol as pr
from .posterior import condition,perturb
from .data import split_rows,targets


def initialize(model,d,a,update=True,draw=None):
    if 'base' in model:
        r,z,sd=condition(model,d,a if update else a[:0])
        if draw is not None:r=perturb(model,r,sd,draw)
        _,r,total,t=history(a,r,len(a),d.mean,d.sd,update)
        return np.pad(r,((0,0),(0,12))),total,t
    from .neural import encode
    return encode(model,d,a,update,draw)


@njit(cache=True)
def event(r,seconds,gap,prior,t,mean,sd,process=0.,observed=np.nan,actual=-1.):
    phi=np.exp(-gap/r[3])
    var=(1-phi*phi)*r[5]*r[3]/2
    r[10]=phi*r[10]+np.sqrt(var)*process
    r[11]=phi*phi*r[11]+var
    neural=r[12]>0
    if neural:
        r[18]*=np.exp(-gap/r[12])
        r[19]*=np.exp(-gap/r[13])
    level=r[0]+r[10]+r[18]+r[19]
    u=actual if actual>=0 else dose(seconds,level,r[1],r[9])
    y=level+r[1]*u**.3
    noise=r[4]**2+(r[6]*y)**2
    if np.isfinite(observed):
        g=r[11]/(noise+r[11])
        r[10]+=g*(observed-y)
        r[11]*=1-g
    if seconds>0:
        if neural:
            action=np.log1p(seconds/60)
            r[18]+=r[14]*action*(1+np.tanh(r[16]*action+r[20]*np.log1p(gap)))
            r[19]+=r[15]*np.sqrt(action)*(1+np.tanh(r[17]*action+r[21]*np.log1p(t)/5))
        k=r[2]*np.exp(r[7]*(np.log1p(prior)-mean[0])/sd[0]+r[8]*(np.log1p(t)-mean[1])/sd[1])
        if k>0:r[10]+=min(np.exp(1.5),max(np.exp(-12.),k))*np.sqrt(u)
    return level,y,np.sqrt(noise+r[11]),u,np.sqrt(noise)


@njit(cache=True)
def future(r,total,t,a,mean,sd):
    prev=np.full(20,t)
    out=np.empty((len(a),2))
    visit=-1.
    lag=total
    for i,row in enumerate(a):
        if visit!=row[2]:visit=row[2];lag=total
        j=int(row[1])
        _,y,s,u,_=event(r[j],row[6],row[3]-prev[j],lag,row[3],mean,sd)
        prev[j]=row[3]
        out[i,0]=y;out[i,1]=s;total+=u
    return out


def predictions(model,d,people,axis='visits',limit=5,update=True,draws=0):
    for i in people:
        a=d.rows[i]
        idx=targets(a,axis,limit)
        if not idx:continue
        prefix,n=split_rows(a,axis,limit)
        end=max(max(v) for v in idx.values())+1
        r,total,t=initialize(model,d,prefix,update)
        pred=future(r,total,t,a[n:end],d.mean,d.sd)
        if draws and 'base' in model:
            rng=np.random.default_rng(6101+int(i))
            base,_,sd=condition(model,d,prefix if update else prefix[:0])
            sample=[]
            for _ in range(draws):
                p=perturb(model,base,sd,rng)
                p=history(prefix,p,len(prefix),d.mean,d.sd,update)[1]
                sample.append(future(np.pad(p,((0,0),(0,12))),total,t,a[n:end],d.mean,d.sd))
            x=np.array(sample)
            pred[:,0]=x[:,:,0].mean(0)
            pred[:,1]=np.sqrt(x[:,:,0].var(0)+(x[:,:,1]**2).mean(0))
        for h,indices in idx.items():
            for j in indices:
                y,s=pred[j-n]
                yield [int(i),h,int(j),int(a[j,1]),float(a[j,5]),float(y),float(s),float(a[j,4]),float(a[j,9])]


def scores(rows):
    from scipy.special import ndtr
    x=np.array(rows)
    out={}
    for h in np.unique(x[:,1]):
        a=x[x[:,1]==h]
        _,ix,num=np.unique(a[:,0],return_counts=True,return_inverse=True)
        w=1/num[ix]/len(num)
        y,p,s=a[:,4:7].T
        err=p-y
        z=err/s
        crps=s*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-z*z/2)-1/np.sqrt(np.pi))
        out[str(int(h))]=dict(n=len(a),patients=len(num),rmse=float(np.sqrt(w@err**2)),mae=float(w@abs(err)),crps=float(w@crps),
            coverage90=float(w@(abs(z)<=1.644854)),width90=float(w@s*3.289708),coverage95=float(w@(abs(z)<=1.959964)),width95=float(w@s*3.919928))
    return out


def criterion(rows):
    s=scores(rows)
    return (s['1']['rmse']+s['5']['rmse'])/2


@njit(cache=True)
def rollout(r,total,t,actions,mean,sd,noise):
    tests=np.empty((14,10))
    hits=0
    for day in range(183):
        for kind in range(2):
            if kind==0 and day%14:continue
            if kind==1 and day>=182:continue
            lag=total
            for j in range(10):
                seconds=15. if kind==0 else actions[day,j]*60.
                gap=0. if day==0 or kind==1 and day%14==0 else 1.
                level,y,s,u,measurement=event(r[j],seconds,gap,lag,t+day,mean,sd,noise[day,j])
                if kind==0:tests[day//14,j]=level
                hits+=int(u>=2.073)
                total+=u
    return tests,hits


def gate(model,d):
    rng=np.random.default_rng(2101)
    bad=0
    contrast=[]
    for i in d.val:
        a=split_rows(d.rows[i])[0]
        assert (np.diff(a[:,3])>=0).all()
        state=initialize(model,d,a)
        for draw in range(16):
            z=rng.standard_normal((183,10))
            r,total,t=state
            values=[rollout(r[d.ids].copy(),total,t,pr.fixed(m),d.mean,d.sd,z)[0] for m in ['P0','P2']]
            bad+=int(not np.isfinite(values).all() or np.max(np.abs(values))>100)
            contrast.append(np.mean(np.abs(values[0][-1]-values[1][-1])))
    diff=float(np.nan_to_num(np.mean(contrast)))
    return dict(failures=bad,paths=len(contrast)*2,contrast=diff,eligible=bad==0 and diff>1e-8)
