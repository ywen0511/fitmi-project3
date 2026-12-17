"""Free-scale Gaussian variational posterior, reference OU likelihood and prefix inference."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from p3.study import history,mechanistic
from .data import Cohort,split_rows
from .grid import CFG


def prior(p,q,d):
    x=q.mean.detach().numpy()
    base=mechanistic(p,x,d)
    with torch.no_grad():
        L,_,_,variance=q.moments()
    return dict(base=torch.tensor(base),between=torch.tensor(x[p.msl]),center=torch.tensor(d.center),
                scale=torch.tensor(np.exp(x[p.scale][6:])),global_mean=q.mean[:p.G].detach().clone(),
                global_cholesky=L.detach().clone(),global_sd=variance[:p.G].sqrt().detach(),preproc=d.preproc,
                slopes=len(p.pop),task_start=p.tsl.start)


def condition(model,d,rows):
    base=model['base'].numpy().copy()
    sd=model['scale'].numpy()
    valid=rows[rows[:,8]>=0]
    avg=(valid[:,10:12]-model['center'].numpy()).sum(0)/(len(valid)+10)
    base[:,2]*=np.exp(avg@model['between'].numpy())
    def decode(z):
        r=base.copy()
        r[:,:6]*=np.exp(z[:6])
        r[:,7:7+len(z)-6]+=z[6:]
        r[:,11]=r[:,3]*r[:,5]/2
        return r
    def loss(z):
        pred=history(rows,decode(z),len(rows),d.mean,d.sd)[0][rows[:,8]>=0]
        return float(.5*np.square(z/sd).sum()+np.sum(np.log(pred[:,1])+.5*np.square((valid[:,5]-pred[:,0])/pred[:,1])))
    z=np.zeros_like(sd)
    if not len(valid):return base,z,sd
    result=minimize(loss,z,method='L-BFGS-B',bounds=[(-4*s,4*s) for s in sd],options={'maxiter':45})
    z=result.x
    # Diagonal Laplace precision from the prefix log posterior at the mode.
    h=np.eye(len(z))*.001
    precision=np.array([(loss(z+i)-2*loss(z)+loss(z-i))*1e6 for i in h])
    return decode(z),z,np.minimum(sd,1/np.sqrt(np.maximum(precision,.01)))


def perturb(model,r,sd,rng):
    p=r.copy()
    raw=model['global_cholesky'].numpy()@rng.normal(size=len(model['global_mean']))
    t=model['task_start']
    person=rng.normal(size=len(sd))*sd
    p[:,:6]*=np.exp(raw[:6]+raw[t:t+120].reshape(20,6)+person[:6])
    p[:,6]*=np.exp(raw[6])
    p[:,7:7+model['slopes']]+=raw[7:7+model['slopes']]+person[6:]
    p[:,11]=p[:,3]*p[:,5]/2
    return p


def optimize(c,d,name,count,seed,score=None):
    p,x=d.problem(name.upper())
    from engine import VI
    from p3.refit import neutral_state
    rng=torch.Generator().manual_seed(seed)
    s=c.s
    warm=CFG['vi']['warmup'] if count>50 else 4
    if 'vi' not in s:
        init=p.initial(neutral_state(p),start=seed%100)
        w=torch.nn.Parameter(torch.tensor(init))
        warm_opt=torch.optim.Adam([w],lr=.03)
        if 'warm' in s:
            w.data.copy_(s['warm']);warm_opt.load_state_dict(s['warmopt'])
        for j in range(s.get('pre',0),warm):
            warm_opt.zero_grad()
            v,g=p.objective(w.detach().numpy())
            w.grad=torch.tensor(g)
            torch.nn.utils.clip_grad_norm_([w],100,error_if_nonfinite=True)
            warm_opt.step()
            s.update(warm=w.detach(),warmopt=warm_opt.state_dict(),pre=j+1)
            c.poll()
        x=w.detach().numpy()
    vi=VI(p,x)
    opt=torch.optim.Adam(vi.parameters(),lr=.003)
    if 'vi' in s:
        vi.load_state_dict(s['vi']);opt.load_state_dict(s['optimizer']);rng.set_state(s['generator'])
    for step in range(s.get('iteration',0)+1,count+1):
        opt.zero_grad()
        elbo=vi.objective(rng)/p.n
        elbo.backward()
        torch.nn.utils.clip_grad_norm_(vi.parameters(),20,error_if_nonfinite=True)
        opt.step()
        s.update(iteration=step,step=step,vi=vi.state_dict(),optimizer=opt.state_dict(),generator=rng.get_state(),
                 examples=step*p.n,lineage='neutral reference VI '+d.signature)
        err=float(elbo.detach())
        s.setdefault('elbo',[]).append(err)
        improve=False
        assess=step%25==0 or step==count
        if assess:
            model=prior(p,vi,d)
            val=float(score(model)) if score else float(np.mean(s['elbo'][-25:]))
            s.setdefault('curve',[]).append([step,err,val])
            if val<s.get('best',float('inf')):
                s.update(best=val,selected=step,model=model)
                improve=True
        c.poll(milestone=assess,best=improve)
    return p,vi,s['model']


def reference_check(p,q):
    # Independent one-dimensional quadrature for the conditional learning intercept.
    x=q.mean.detach().numpy().copy()
    j=p.ue[0,2]
    from scipy.optimize import minimize_scalar
    def value(z):
        x[j]=z
        return p.objective(x)[0]
    mode=minimize_scalar(value,bounds=(-2,2),method='bounded').x
    var=1e-6/(value(mode+.001)+value(mode-.001)-2*value(mode))
    grid=mode+np.linspace(-6,6,121)*np.sqrt(var)
    w=softmax(-np.array([value(z) for z in grid]))
    mu=w@grid
    sd=np.sqrt(w@np.square(grid-mu))
    return dict(reference_mean=float(mu),reference_sd=float(sd),laplace_mean=float(mode),
                laplace_sd=float(np.sqrt(var)),standardized_error=float(abs(mu-mode)/sd),
                full_vi_mean=float(q.mean[j].detach()),full_vi_sd=float(q.moments()[-1][j].detach().sqrt()))


def run(c):
    d=Cohort('diagnostic')
    done=c.s.get('starts',[])
    for k in range(len(done),2):
        p,q,model=optimize(c,d,'p4c',50,c.seed+k)
        result=reference_check(p,q)
        a=d.rows[d.train[0]]
        empty=condition(model,d,a[:0])
        assert np.array_equal(empty[0],model['base'].numpy())
        probes=[condition(model,d,d.rows[i][:40])[1][6:].tolist() for i in d.train[:5]]
        assert np.ptp(np.array(probes),axis=0).max()>1e-8
        result.update(start=k,slopes=probes,curve=c.s['curve'],finite=bool(torch.isfinite(model['global_sd']).all()))
        done.append(result)
        c.s=dict(starts=done,step=(k+1)*50,examples=(k+1)*50*p.n,model=model,lineage='training subset VI',curve=result['curve'])
        c.poll(milestone=True)
    c.finish(dict(starts=2,finite=all(r['finite'] for r in done),errors=[r['standardized_error'] for r in done],
                  passed=all(r['finite'] and r['standardized_error']<.25 for r in done),
                  mean_difference=abs(done[0]['full_vi_mean']-done[1]['full_vi_mean'])))
