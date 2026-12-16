"""Same FitMi likelihood/priors; centered intercepts, noncentered user slopes.

Data-only fitting. Simulation truth is never an argument to the estimator.
The Gaussian family has a dense global/task block and conditional user blocks.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,time,shutil,hashlib
import numpy as np
import torch
from torch import nn
from scipy import sparse
from scipy.optimize import minimize
from core import pack,likelihood
from active_core import evaluate

ROOT=Path(__file__).resolve().parents[1];DT=torch.float64
CODE_BYTES=Path(__file__).read_bytes();CODE_HASH=hashlib.sha256(CODE_BYTES).hexdigest()
torch.set_num_threads(1)
REFERENCE=np.log([.25,.4,.03,60.,.15,.0008])
MODELS={'M0':[], 'time':[2], 'practice':[1], 'both':[1,2]}

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

class Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,c,p):
        v,g=evaluate(c.detach().numpy(),p.fields,*p.pk);ctx.save_for_backward(torch.from_numpy(g));return torch.tensor(v.sum(),dtype=DT)
    @staticmethod
    def backward(ctx,g):return ctx.saved_tensors[0]*g,None

class Problem:
    def __init__(self,eps,model='both',individual=False,cre=False):
        self.eps=eps;self.model=model;self.individual=individual;self.cre=cre;self.cols=MODELS[model]
        self.users=sorted({e['uid'] for e in eps});self.tasks=sorted({e['task'] for e in eps});self.U=len(self.users);self.T=len(self.tasks)
        self.ui=np.array([self.users.index(e['uid']) for e in eps]);self.ti=np.array([self.tasks.index(e['task']) for e in eps]);self.ne=len(eps)
        self.pk=pack(eps,'M4',True);assert np.all(self.pk[-1]<=0);self.n=int((self.pk[-1]==0).sum())
        self.pop=[(p,col) for col in self.cols for p in ([2,3,0] if col==2 else [2,3])]
        self.K=len(self.cols) if individual else 0;self.R=6+self.K
        self.psl=slice(7,7+len(self.pop));off=self.psl.stop;self.cresl=slice(off,off+(3 if cre=='correlated' else 2 if cre else 0));off=self.cresl.stop;self.tsl=slice(off,off+6*self.T);off=self.tsl.stop
        nodeuser=np.repeat(self.ui,self.pk[1]-self.pk[0]);obs=self.pk[-1]==0;counts=np.bincount(nodeuser[obs],minlength=self.U)
        averages=np.column_stack([np.bincount(nodeuser[obs],weights=self.pk[3][obs,k],minlength=self.U)/counts for k in [1,2]])
        self.between=averages-averages.mean(0);self.between_tensor=torch.tensor(self.between)
        self.scale=slice(off,off+12+self.K);self.G=self.scale.stop;self.dim=self.G+self.U*self.R
        self.ue=np.arange(self.G,self.dim).reshape(self.U,self.R);self.te=np.arange(self.tsl.start,self.tsl.stop).reshape(self.T,6)
        self.layers=[]
        for si in range(2):
            for p in range(6):self.layers.append(dict(indices=(self.te if si==0 else self.ue)[:,p],scale=self.scale.start+6*si+p,centered=True,prior=.7,key='task' if si==0 else 'user',p=p,col=0))
        for k,col in enumerate(self.cols if individual else []):self.layers.append(dict(indices=self.ue[:,6+k],scale=self.scale.start+12+k,centered=False,prior=.2,key='slope',p=2,col=col))
        self.fields=np.array(sorted({*( (p,0) for p in range(7)),*self.pop}),dtype=np.int64)
        self.pm=np.zeros(self.dim);self.pm[:6]=REFERENCE;self.pm[6]=np.log(.1);self.ps=np.ones(self.dim);self.ps[:6]=2.;self.ps[self.psl]=.35;self.ps[self.cresl]=.5 if cre=='correlated' else 2.
        self.eui=torch.tensor(self.ui);self.eti=torch.tensor(self.ti)

    def coefficients(self,x):
        c=torch.zeros((self.ne,8,3),dtype=DT);u=x[self.G:].reshape(self.U,self.R);t=x[self.tsl].reshape(self.T,6)
        c[:,:6,0]=x[:6]+t[self.eti]+u[self.eui,:6];c[:,6,0]=x[6]
        if self.cre and self.cre!='correlated':c[:,2,0]+=self.between_tensor[self.eui]@x[self.cresl]
        for j,(p,col) in enumerate(self.pop):c[:,p,col]=x[self.psl.start+j]
        for l in self.layers:
            if not l['centered']:c[:,2,l['col']]+=torch.exp(x[l['scale']])*x[l['indices']][self.eui]
        return c

    def prior(self,x):
        pm=torch.tensor(self.pm);ps=torch.tensor(self.ps);v=.5*(((x-pm)/ps)**2).sum()
        for l in self.layers:
            s=x[l['scale']];a=x[l['indices']];v-=.5*s*s;v+=.5*torch.exp(2*s)/l['prior']**2-s
            if l['centered']:v-=.5*(a*a).sum();v+=.5*torch.exp(-2*s)*(a*a).sum()+len(a)*s
        if self.cre=='correlated':
            from correlated import prior_adjustment
            v+=prior_adjustment(self,x)
        return v

    def objective(self,xx):
        x=torch.tensor(xx,dtype=DT,requires_grad=True);v=Loss.apply(self.coefficients(x),self)+self.prior(x);g=torch.autograd.grad(v,x)[0]
        return float(v.detach()),g.numpy()

    def initial(self,state,start=0):
        x=np.zeros(self.dim);x[:6]=state['means.global'].numpy();x[6]=float(state['means.log_relative'])
        for l in self.layers:
            if l['centered']:
                si=0 if l['key']=='task' else 1;s=float(state['means.log_intercept_scale'][si,l['p']]);x[l['scale']]=s;x[l['indices']]=state[f"means.{l['key']}"][:,l['p']].numpy()*np.exp(s)
            else:x[l['scale']]=np.log(.08);x[l['indices']]=0.
        if start:
            rng=np.random.default_rng(9711+start);x[:6]+=rng.normal(0,.08,6);x[self.psl]=rng.normal(0,.12,len(self.pop))
            x[self.G:]+=rng.normal(0,.03,self.dim-self.G)
        return x

    def hessian(self,x):
        """Observed Hessian via episode coefficient sensitivities and exact prior."""
        c=self.coefficients(torch.tensor(x,dtype=DT)).detach().numpy();nf=len(self.fields);fm={tuple(a):i for i,a in enumerate(self.fields)};rows=[];cols=[];vals=[]
        def add(field,j,v):
            rows.extend((np.arange(self.ne)*nf+fm[field]).tolist());cols.extend(np.broadcast_to(j,(self.ne,)).tolist());vals.extend(np.broadcast_to(v,(self.ne,)).tolist())
        for p in range(7):add((p,0),p,1.)
        for j,field in enumerate(self.pop):add(field,self.psl.start+j,1.)
        if self.cre:
            for j in range(2):add((2,0),self.cresl.start+j,self.between[self.ui,j])
        for l in self.layers:
            idx=self.ti if l['key']=='task' else self.ui
            if l['centered']:add((l['p'],0),l['indices'][idx],1.)
            else:
                s=np.exp(x[l['scale']]);add((2,l['col']),l['indices'][idx],s);add((2,l['col']),l['scale'],s*x[l['indices']][idx])
        J=sparse.csr_matrix((vals,(rows,cols)),shape=(self.ne*nf,self.dim));local=np.zeros((self.ne,nf,nf))
        for j,(p,col) in enumerate(self.fields):
            a=c.copy();b=c.copy();a[:,p,col]+=1e-4;b[:,p,col]-=1e-4;ga=evaluate(a,self.fields,*self.pk)[1];gb=evaluate(b,self.fields,*self.pk)[1]
            for i,(pp,cc) in enumerate(self.fields):local[:,i,j]=(ga[:,pp,cc]-gb[:,pp,cc])/2e-4
        asym=float(np.max(abs(local-local.transpose(0,2,1))));local=(local+local.transpose(0,2,1))/2
        H=(J.T@sparse.block_diag(list(local),format='csr')@J).toarray()+np.diag(1/self.ps**2)
        grad=evaluate(c,self.fields,*self.pk)[1]
        for l in self.layers:
            j=l['scale'];ii=l['indices'];a=x[ii];s=x[j];H[j,j]-=1;H[j,j]+=2*np.exp(2*s)/l['prior']**2
            if l['centered']:
                v=np.exp(-2*s);H[ii,ii]+=v-1;H[j,j]+=2*v*np.dot(a,a);H[j,ii]+=-2*v*a;H[ii,j]+=-2*v*a
            else:
                ag=np.bincount(self.ui,weights=grad[:,2,l['col']],minlength=self.U)*np.exp(s);H[j,j]+=np.dot(ag,a);H[ii,j]+=ag;H[j,ii]+=ag
        return (H+H.T)/2,asym

class VI(nn.Module):
    def __init__(self,p,x,H=None):
        super().__init__();self.p=p;G=p.G;R=p.R
        self.mean=nn.Parameter(torch.tensor(x));self.register_buffer('pm',torch.tensor(p.pm));self.register_buffer('ps',torch.tensor(p.ps))
        if H is None:
            L=np.eye(G)*.03;U=np.broadcast_to(np.eye(R)*.08,(p.U,R,R)).copy();B=np.zeros((p.U,R,G));info=dict(method='diagonal')
        else:
            # Normalize curvature before damping, preserving units across parameters.
            diag=np.maximum(abs(np.diag(H)),1.);scale=1/np.sqrt(diag);N=H*scale[:,None]*scale[None,:];mine=float(np.linalg.eigvalsh(N)[0]);ridge=max(1e-3,1e-3-mine)
            H=H+np.diag(diag*ridge);A=np.zeros((p.U,R,G));U=np.zeros((p.U,R,R));S=H[:G,:G].copy()
            for u in range(p.U):
                ii=p.ue[u];C=np.linalg.inv(H[np.ix_(ii,ii)]);A[u]=-C@H[ii,:G];U[u]=np.linalg.cholesky(C);S+=H[:G,ii]@A[u]
            V=np.linalg.inv((S+S.T)/2);L=np.linalg.cholesky((V+V.T)/2)
            B=np.stack([np.linalg.solve(U[u],A[u]@L) for u in range(p.U)])
            # Limit initial marginal SD only, without changing the posterior target.
            fullv=np.r_[np.sum(L*L,axis=1),np.sum(U*U,axis=2).ravel()+np.sum((A@L)**2,axis=2).ravel()]
            caps=np.full(p.dim,1.);caps[:7]=.5;caps[p.psl]=.2;caps[p.scale]=.4
            ratio=np.minimum(1.,caps/np.sqrt(fullv));L*=ratio[:G,None];U*=ratio[G:].reshape(p.U,R,1)
            info=dict(method='observed-Hessian block Gaussian',normalized_min_eigenvalue=mine,normalized_ridge=ridge,initial_variance_capped=int((ratio<1).sum()))
        rg=L/np.diag(L)[:,None];np.fill_diagonal(rg,np.log(np.diag(L)))
        ru=U/np.diagonal(U,axis1=1,axis2=2)[:,:,None]
        for u in range(p.U):np.fill_diagonal(ru[u],np.log(np.diag(U[u])))
        self.rawG=nn.Parameter(torch.tensor(rg));self.rawU=nn.Parameter(torch.tensor(ru));self.B=nn.Parameter(torch.tensor(B));self.initial_info=info

    def matrices(self):
        G=torch.exp(torch.diag(self.rawG).clamp(-9,2))[:,None]*(torch.eye(self.p.G,dtype=DT)+torch.tril(self.rawG,-1))
        U=torch.exp(torch.diagonal(self.rawU,dim1=1,dim2=2).clamp(-9,2))[:,:,None]*(torch.eye(self.p.R,dtype=DT)[None]+torch.tril(self.rawU,-1))
        return G,U
    def moments(self):
        L,U=self.matrices();C=U@self.B;v=torch.cat([(L*L).sum(1),((U*U).sum(2)+(C*C).sum(2)).ravel()]);return L,U,C,v
    def draw(self,ng,nu):
        L,U=self.matrices();return self.mean+torch.cat([L@ng,((U@self.B)@ng+torch.einsum('uij,uj->ui',U,nu)).ravel()])
    def kl(self):
        p=self.p;L,U,C,v=self.moments();m=self.mean
        val=.5*(((m-self.pm)**2+v)/self.ps**2).sum()+torch.log(self.ps).sum()-torch.log(torch.diag(L)).sum()-torch.log(torch.diagonal(U,dim1=1,dim2=2)).sum()-.5*p.dim
        for l in p.layers:
            j=l['scale'];ii=l['indices'];s=m[j];val-=.5*(s*s+v[j]);val+=.5*torch.exp(2*s+2*v[j])/l['prior']**2-s
            if l['centered']:
                cov=(L[ii]@L[j]) if l['key']=='task' else (C.reshape(-1,p.G)[ii-p.G]@L[j]);a=m[ii]
                val-=.5*(a*a+v[ii]).sum();val+=.5*torch.exp(-2*s+2*v[j])*(v[ii]+(a-2*cov)**2).sum()+len(ii)*s
        if p.cre=='correlated':
            from correlated import expected_adjustment
            val+=expected_adjustment(self)
        return val
    def objective(self,gen):
        p=self.p;ng=torch.randn(p.G,dtype=DT,generator=gen);nu=torch.randn(p.U,p.R,dtype=DT,generator=gen)
        return .5*(Loss.apply(p.coefficients(self.draw(ng,nu)),p)+Loss.apply(p.coefficients(self.draw(-ng,-nu)),p))+self.kl()

@torch.no_grad()
def assess(q,pairs=32,seed=7301):
    gen=torch.Generator().manual_seed(seed);v=np.array([float(q.objective(gen)) for _ in range(pairs)])
    return dict(negative_elbo=float(v.mean()),mcse=float(v.std(ddof=1)/np.sqrt(pairs)))

def fit(p,state,dest,start=0,steps=2000,prefit_steps=1200,curvature=True,prefit_mode='free'):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    prior_result=None
    if (dest/'result.json').exists():
        prior_result=json.loads((dest/'result.json').read_text())
        if prior_result['steps']>=steps:return prior_result
        for name in ['result.json','state.pt','posterior.npz']:
            src=dest/name;shutil.copy2(src,dest/f'{src.stem}_{prior_result["steps"]}{src.suffix}')
    begun=time.time();x0=p.initial(state,start%10)
    if (dest/'prefit.npz').exists():z=np.load(dest/'prefit.npz');x=z['x'];H=z['H']
    else:
        count=[0]
        def callback(x):
            count[0]+=1
            if count[0]%200==0:dump(dest/'progress.json',dict(phase='prefit',iteration=count[0],seconds=time.time()-begun))
        bounds=None
        if prefit_mode=='fixed_scales':bounds=[(float(x0[j]),float(x0[j])) if p.scale.start<=j<p.scale.stop else (None,None) for j in range(p.dim)]
        opt=minimize(p.objective,x0,jac=True,bounds=bounds,method='L-BFGS-B',callback=callback,options=dict(maxiter=prefit_steps,ftol=1e-12,gtol=1e-5,maxcor=50,maxls=40))
        x=opt.x;v,g=p.objective(x);H,asym=p.hessian(x);np.savez_compressed(dest/'prefit.npz',x=x,H=H)
        dump(dest/'prefit.json',dict(success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),objective=v,gradient_max=float(abs(g).max()),hessian_asymmetry=asym,mode=prefit_mode,purpose='data-only initialization, not posterior inference; all quantities free in subsequent VI'))
    if prefit_mode=='fixed_scales':
        H=H.copy();ii=np.arange(p.scale.start,p.scale.stop);diag=np.maximum(np.diag(H)[ii],25.);H[ii,:]=0.;H[:,ii]=0.;H[ii,ii]=diag
    q=VI(p,x,H if curvature else None);dump(dest/'initialization.json',q.initial_info)
    torch.manual_seed(42100+start);gen=torch.Generator().manual_seed(55100+start);opt=torch.optim.Adam(q.parameters(),lr=.002);hist=[];best=float('inf');beststate=None;first=0
    initial=assess(q,16)
    if prior_result:
        cp=torch.load(dest/'checkpoint.pt',weights_only=False,map_location='cpu');q.load_state_dict(cp['state']);first=cp['step'];hist=cp['history'];best=min(a['negative_elbo'] for a in hist);beststate=cp['best_state'];initial=prior_result['initial']
        if 'optimizer' in cp:opt.load_state_dict(cp['optimizer']);gen.set_state(cp['rng'])
        else:gen.manual_seed(55100+start+first)
    for step in range(first,steps):
        for group in opt.param_groups:group['lr']=.002 if step<steps*.6 else .0005
        opt.zero_grad();v=q.objective(gen)/p.n;v.backward()
        direction=None
        if start>=30:
            # Gaussian natural mean step; same objective/family, covariance-aware conditioning.
            with torch.no_grad():
                g=q.mean.grad*p.n;L,U,C,_=q.moments();gu=g[p.G:].reshape(p.U,p.R);shared=L.T@g[:p.G]+torch.einsum('uig,ui->g',C,gu)
                direction=torch.cat([L@shared,(C@shared+torch.einsum('uij,ukj,uk->ui',U,U,gu)).ravel()])
                direction*=.15 if step<steps*.6 else .05
                direction*=min(1.,.15/max(1e-12,float(direction.abs().max())))
            q.mean.grad=None
        torch.nn.utils.clip_grad_norm_(q.parameters(),20.,error_if_nonfinite=True);opt.step()
        if direction is not None:
            with torch.no_grad():q.mean-=direction
        if (step+1)%250==0 or step+1==steps:
            ev=assess(q,24);r=dict(phase='VI',step=step+1,seconds=time.time()-begun,population=q.mean[p.psl].detach().tolist(),**ev);hist.append(r);dump(dest/'progress.json',r)
            if ev['negative_elbo']<best:best=ev['negative_elbo'];beststate={k:v.detach().clone() for k,v in q.state_dict().items()}
            torch.save(dict(state=q.state_dict(),best_state=beststate,step=step+1,history=hist,optimizer=opt.state_dict(),rng=gen.get_state()),dest/'checkpoint.pt')
    q.load_state_dict(beststate);final=assess(q,96,8311);torch.save(q.state_dict(),dest/'state.pt')
    with torch.no_grad():
        L,U,C,var=q.moments();mean=q.mean.numpy();sd=np.sqrt(var.numpy());gen=torch.Generator().manual_seed(9133);draws=np.stack([q.draw(torch.randn(p.G,dtype=DT,generator=gen),torch.randn(p.U,p.R,dtype=DT,generator=gen)).numpy() for _ in range(1024)])
    np.savez_compressed(dest/'posterior.npz',mean=mean,sd=sd,draws=draws)
    result=dict(model=p.model,individual=p.individual,cre=p.cre,start=start,steps=steps,prefit_mode=prefit_mode,mean_optimizer='Gaussian natural gradient' if start>=30 else 'Adam',seconds=time.time()-begun+(prior_result['seconds'] if prior_result else 0.),initial=initial,**final,population=[dict(parameter=pp,feature=col,mean=float(mean[p.psl.start+j]),sd=float(sd[p.psl.start+j]),interval=[float(mean[p.psl.start+j]-1.96*sd[p.psl.start+j]),float(mean[p.psl.start+j]+1.96*sd[p.psl.start+j])]) for j,(pp,col) in enumerate(p.pop)],history=hist,users=p.users,tasks=p.tasks,n_training=p.n,training_only=True,truth_used_in_estimator=False)
    result['engine_hash']=CODE_HASH
    dump(dest/'result.json',result);print(json.dumps(dict(completed=str(dest),seconds=result['seconds'],population=result['population'],**final)),flush=True);return result
