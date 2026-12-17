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
        assess=step%CFG['vi']['validation_every']==0 or step==count
        if assess:
            model=prior(p,vi,d)
            val=float(score(model)) if score else float(np.mean(s['elbo'][-25:]))
            s.setdefault('curve',[]).append([step,err,val])
            if val<s.get('best',float('inf')):
                s.update(best=val,selected=step,model=model)
                improve=True
        c.poll(milestone=assess,best=improve)
    return p,vi,s['model']


def diagnostic(c,d):
    # Fit VI independently from neutral starts. Transform only the HMC coordinates.
    starts=c.s.get('starts',[])
    for j in range(len(starts),3):
        p,q,model=optimize(c,d,'p4c',1200,1701+j)
        loss=c.s['elbo']
        change=abs(np.mean(loss[-50:])-np.mean(loss[-100:-50]))/max(abs(np.mean(loss[-50:])),1e-12)
        starts.append(dict(curve=c.s['curve'],change=float(change),state=q.state_dict(),model=model,
                           mu=q.mean.detach().clone(),sd=q.moments()[-1].detach().sqrt()))
        c.s=dict(starts=starts,step=1200*(j+1),lineage='inner training VI and independent Hamiltonian reference')
        c.poll(milestone=True)
    p,x=d.problem('P4C')
    from engine import VI
    from nuts_bridge import AffineTarget,rank_diagnostics
    best=min(starts,key=lambda v:v['curve'][-1][-1])
    q=VI(p,x);q.load_state_dict(best['state'])
    target=AffineTarget(p,q)
    idx=np.r_[np.arange(p.dim)[p.scale],np.arange(p.dim)[p.psl],p.ue[:3,6:].ravel()]
    chains=c.s.setdefault('chains',[])
    for j in range(len(chains),4):
        rng=np.random.default_rng(7101+j)
        s=c.s
        z=s['z'].numpy().copy() if 'z' in s else rng.normal(size=p.dim)*.1
        if 'hmc_rng' in s:rng.bit_generator.state=s['hmc_rng']
        value,gradient=target(z)
        logh=s.get('logh',-3.)
        draws=s.setdefault('draws',[])
        for n in range(s.get('n',0),2500):
            h=np.exp(logh)*rng.uniform(.8,1.2)
            momentum=rng.normal(size=p.dim)
            energy=value+.5*momentum@momentum
            pos=z.copy()
            v=momentum-.5*h*gradient
            length=int(rng.integers(12,37))
            with np.errstate(all='ignore'):
                for step in range(length):
                    pos+=h*v
                    candidate,g=target(pos)
                    if not np.isfinite(candidate) or not np.isfinite(g).all():break
                    v-=h*g*(.5 if step==length-1 else 1.)
                delta=energy-candidate-.5*v@v
            prob=np.exp(min(0.,delta)) if np.isfinite(delta) and np.isfinite(g).all() and step==length-1 else 0.
            if rng.random()<prob:z,value,gradient=pos,candidate,g
            if n<1000:logh=float(np.clip(logh+.45*(prob-.85)/(1+n/20)**.5,-10.,-.2))
            else:draws.append([*target.decode(z)[idx].tolist(),float(prob)])
            s.update(z=torch.tensor(z),n=n+1,hmc_rng=rng.bit_generator.state,logh=logh,step=3600+j*2500+n+1)
            if n%10==0:c.poll()
        chains.append(torch.tensor(draws,dtype=torch.float64))
        for key in ['z','n','draws','hmc_rng','logh']:del s[key]
        c.poll(milestone=True)
    raw=torch.stack(chains).numpy()
    a=raw[:,:,:-1]
    stats=rank_diagnostics(a)
    mu=a.mean((0,1));sd=a.std((0,1))
    assert np.isfinite(a).all() and (sd>0).all()
    err=np.abs(best['mu'].numpy()[idx]-mu)/sd
    ratio=best['sd'].numpy()[idx]/sd
    spread=np.ptp([r['mu'].numpy()[idx] for r in starts],axis=0)/sd
    valid=bool(np.max(stats['rhat'])<=1.05 and min(np.min(stats[k]) for k in ('bulk_ess','tail_ess'))>=100)
    accepted=bool(valid and err.max()<=1 and ratio.min()>=.5 and ratio.max()<=2 and spread.max()<=2 and max(r['change'] for r in starts)<.01)
    s.update(indices=idx.tolist(),reference={k:v.tolist() for k,v in stats.items()},mean=mu.tolist(),sd=sd.tolist(),
        errors=err.tolist(),ratios=ratio.tolist(),spread=spread.tolist(),examples=3600*p.n)
    c.finish(dict(chains=4,retained=1500,parameters=len(idx),reference_valid=valid,accepted=accepted,
                  max_rhat=float(stats['rhat'].max()),min_ess=float(min(stats['bulk_ess'].min(),stats['tail_ess'].min())),
                  max_error=float(err.max()),sd_range=[float(ratio.min()),float(ratio.max())],acceptance=float(raw[:,:,-1].mean())))


def run(c):diagnostic(c,Cohort('diagnostic'))


def train(c,d,setting):
    from p3.v1.dynamics import predictions,criterion,scores
    from .runtime import load
    name={12:'p40',13:'p4d',14:'p4c'}[c.job['model']]
    def validation(model):return criterion(list(predictions(model,d,d.val)))
    refit=c.job['kind']=='refit'
    count=CFG['vi']['steps']
    if refit:count=load(c.job['dependencies'][setting])['selected']
    if c.job['kind'] in ('development','fold'):
        starts=c.s.get('starts',[])
        for j in range(len(starts),3):
            p,q,model=optimize(c,d,name,count,c.seed+j,validation)
            starts.append(dict(model=model,curve=c.s['curve'],selected=c.s['selected'],elbo=c.s['elbo'],
                               best=c.s['best'],vi=c.s['vi'],optimizer=c.s['optimizer']))
            c.s=dict(starts=starts,step=(j+1)*count,examples=(j+1)*count*p.n,lineage='three independent neutral starts')
            c.poll(milestone=True)
        setting=int(np.argmin([s['best'] for s in starts]))
        c.s.update(starts[setting])
    else:optimize(c,d,name,count,c.seed+setting,None if refit else validation)
    s=c.s
    a=s['elbo']
    change=abs(np.mean(a[-50:])-np.mean(a[-100:-50]))/max(1e-12,abs(np.mean(a[-50:]))) if len(a)>=100 else 1.
    if not refit:
        rows=list(predictions(s['model'],d,d.val,draws=512))
        table=scores(rows)
        objective=criterion(rows);crps=float(np.mean([v['crps'] for v in table.values()]))
        s['rows']=rows
    else:objective=crps=None
    s['model']['id']=c.job['model']
    c.finish(dict(objective=objective,crps=crps,seconds=c.elapsed(),start=setting,
                  change=float(change),converged=bool(change<.01),reference=load('posterior')['metrics']['accepted']))
