"""Weekly planning and blinded paired evaluation under the frozen patient generator."""
import json,time
import numpy as np
import torch
from numba import njit
from p3 import protocol as pr
from .runtime import load
from .data import Cohort,split_rows
from .grid import DIR
from .dynamics import initialize,event
LIB=np.array(json.loads((DIR/'library.json').read_text()))[:8]
EQUAL=pr.fixed('P2')
BETA=pr.weights('main')[1]/pr.SD


def build(tokens,cap=60,budget=180):
    """One categorical decision per day and task, plus global stop."""
    x=np.zeros(len(tokens),int)
    left=budget
    for i,k in enumerate(tokens):
        if i%10==0:daily=cap
        if k==cap+1:break
        assert 0<=k<=min(left,daily)
        x[i]=k;daily-=k;left-=k
    return x.reshape(-1,10)


@njit(cache=True)
def sample(uniform,prob):
    n,h=uniform.shape[:2]
    x=np.zeros((n,h,7,10))
    for i in range(n):
        for w in range(h):
            left=180
            for k in range(70):
                if not left:break
                if k%10==0:daily=60
                limit=min(left,daily)
                if limit==0:continue
                p=prob[w,k]
                s=p[61]
                for j in range(limit+1):s+=p[j]
                u=uniform[i,w,k]*s-p[61]
                if u<0:break
                j=0
                while j<limit and u>p[j]:
                    u-=p[j];j+=1
                x[i,w,k//10,k%10]=j
                left-=j;daily-=j
    return x


@njit(cache=True)
def values(b,total,t,mean,sd,start,x,greedy):
    out=np.zeros(len(x))
    end=start+7 if greedy else 182
    for i in range(len(x)):
        r=b.copy()
        u=total
        for day in range(start,end):
            for kind in range(2):
                if kind==0 and (day==start or day%14):continue
                lag=u
                for j in range(10):
                    minutes=.25 if kind==0 else (x[i,day-start,j] if day-start<x.shape[1] else EQUAL[day,j])
                    dt=0. if day==0 or (kind==1 and day%14==0) else 1.
                    u+=event(r[j],60*minutes,dt,lag,t+day,mean,sd)[3]
        for j in range(10):
            level=event(r[j],0.,1.,u,t+end,mean,sd)[0]
            out[i]+=level*BETA[j]
    return out


def plan(b,total,t,d,day,rng,method,restricted):
    if method=='equal':return EQUAL[day:day+7].copy()
    h=min(2,(168-day)//7)
    p=np.broadcast_to(np.r_[np.exp(-np.arange(61)/3.2),.003],(h,70,62)).copy()
    prob=np.ones((h,8))/8
    best=-np.inf
    for it in range(2 if method=='cem' else 1):
        if restricted:
            choices=np.stack([rng.choice(8,64,p=q) for q in prob],1)
            if method=='greedy':choices=np.arange(8).reshape(-1,1)
            x=LIB[choices].astype(float)
        else:x=sample(rng.random((64,h,70)),p)
        if method=='random':return x[0,0].copy()
        v=values(b,total,t,d.mean,d.sd,day,x.reshape(len(x),-1,10),method=='greedy')
        if v.max()>best:best=v.max();answer=x[v.argmax(),0].copy()
        if method=='greedy':break
        elite=np.argsort(v)[-8:]
        if restricted:
            prob=np.stack([(np.bincount(row,minlength=8)+.125)/9 for row in choices[elite].T])
        else:
            q=np.eye(62)[x[elite].astype(int).reshape(8,h,70)].sum(0)
            p=.2*p+.8*q
    return answer


def draw(model,d,i,rng=None,update=True):
    a=split_rows(d.rows[i])[0]
    r,total,t=initialize(model,d,a,update,rng)
    return r[d.ids].copy(),float(total),float(t)


def context(patient,twin,i,rep,d,e,update=True,population=False):
    rng=np.random.default_rng([5101,int(i),rep])
    p,total,t=draw(patient,e,i,rng)
    b,bt,_=draw(twin,d,i,update=not population)
    return dict(p=p,b=b,total=total,bt=bt,t=t,noise=rng.standard_normal((183,3,10)),
        actions=np.zeros((182,10)),tests=[],measured=[],caps=0,week=0,elapsed=0.,hidden=None)


@njit(cache=True)
def step(p,b,total,bt,t,mean,sd,emean,esd,day,minutes,noise,kind,update):
    lag=total;blag=bt
    caps=0
    levels=np.empty(10);obs=np.empty(10)
    for j in range(10):
        dt=0. if day==0 or (kind==1 and day%14==0) else 1.
        sec=minutes[j]*60
        level,y,s,u,m=event(p[j],sec,dt,lag,t+day,emean,esd,noise[0,j])
        total+=u
        caps+=int(u>=2.073)
        levels[j]=level
        z=max(0.,np.rint(15*(level+pr.NOISE[j]*noise[2,j]))/15) if kind==0 else y+m*noise[1,j]
        obs[j]=z
        expected=event(b[j],sec,dt,blag,t+day,mean,sd,0.)
        bt+=expected[3]
        if update and sec>0:
            pred=expected[0] if kind==0 else expected[1]
            var=pr.NOISE[j]**2 if kind==0 else expected[4]**2
            gain=b[j,11]/(b[j,11]+var)
            b[j,10]+=gain*(z-pred)
            b[j,11]*=1-gain
    return total,bt,caps,levels,obs


def advance(x,d,e,day,kind,update):
    minutes=x['actions'][day] if kind else np.full(10,.25)
    x['total'],x['bt'],caps,level,z=step(x['p'],x['b'],x['total'],x['bt'],x['t'],d.mean,d.sd,e.mean,e.sd,day,minutes,x['noise'][day],kind,update)
    x['caps']+=caps
    if not kind:
        x['tests'].append(level.tolist())
        x['measured'].append(z.tolist())


def week(x,d,e,i,rep,method,restricted,update=True,policy=None):
    w=x['week'];day=w*7
    if day%14==0:advance(x,d,e,day,0,update)
    if day<168:
        start=time.monotonic()
        if policy is not None:
            from .ppo import act
            a,x['hidden']=act(policy,x['b'],x['bt'],w,x['hidden'],restricted)
        else:a=plan(x['b'],x['bt'],x['t'],d,day,np.random.default_rng([4101,int(i),rep,w]),method,restricted)
        x['elapsed']+=time.monotonic()-start
        x['actions'][day:day+7]=a
    for k in range(day,day+7):advance(x,d,e,k,1,update)
    x['week']+=1


def summarize(x,i,rep):
    a=pr.validate(x['actions'],integral=True)
    y=np.array(x['tests'])
    assert y.shape==(14,10)
    score=pr.score(y,52+np.arange(14)*2)
    delta=y[-1]-y[0]
    gain=float(score[-1]-score[0])
    return dict(person=int(i),rep=rep,noise=[5101,int(i),rep],actions=a[:168].astype(int).tolist(),tests=x['tests'],observed=x['measured'],
        gain=gain,task=delta.tolist(),caps=x['caps'],unused=int(4320-a.sum()),violations=0,latency=x['elapsed'],
        **{v:float(gain+pr.retained_gain(delta,v)-pr.retained_gain(delta)) for v in ['S1','S2']})


def simulate(c,patient,twin,d,e,method,restricted=False,update=True,policy=None,small=False,population=False):
    s=c.s
    rows=s.setdefault('rows',[])
    for n in range(len(rows),1 if small else 8*len(d.cases)):
        i,rep=d.cases[n//8],n%8
        if 'active' in s:
            x={k:(v.numpy() if isinstance(v,torch.Tensor) and k!='hidden' else v) for k,v in s['active'].items()}
        else:x=context(patient,twin,i,rep,d,e,update,population)
        while x['week']<26:
            week(x,d,e,i,rep,method,restricted,update,policy)
            if 'bank' in s:
                for entry in s['bank'].values():entry['model'].pop('_net',None)
            s['active']={k:(torch.from_numpy(v) if isinstance(v,np.ndarray) else v) for k,v in x.items()}
            c.poll()
        advance(x,d,e,182,0,update)
        rows.append(summarize(x,i,rep))
        del s['active']
        s.update(step=(n+1)*24,examples=n+1)
        c.poll(milestone=(n+1)%8==0)
    c.finish(dict(trajectories=len(rows),mean=float(np.mean([r['gain'] for r in rows])),violations=0))


def run(c):
    j=c.job
    method='cem' if j['kind']=='cem' else j['model']
    env=load('environment')['model']
    twin=load(j['dependencies'][1])['model']
    assert env['preproc']['split']!=twin['preproc']['split']
    policy=load(j['dependencies'][2])['policy'] if method in ('ppo','rppo') else None
    simulate(c,env,twin,Cohort(),Cohort('environment'),method,j['settings'].get('restricted',False),policy=policy)
