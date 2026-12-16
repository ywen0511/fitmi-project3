"""Portable P2 parameterization extracted from the historical common module."""
import torch, numpy as np
from scipy import sparse
from engine import Problem, REFERENCE, DT
from fisher_core import fisher_evaluate
FEATURE_SD=np.array([1.461521258648519,1.206470699042618])
class P2(Problem):
    """engine.Problem generalized: personal-slope mode and multi-parameter Mundlak terms."""
    def __init__(self,eps,slopes='none',mundlak=()):
        super().__init__(eps,model='both',individual=False,cre=False)
        self.slopes=slopes;self.mundlak=tuple(mundlak);self.individual=slopes!='none'
        self.slope_cols={'none':[],'both':[1,2],'joint':['joint'],'dose':[1],'time':[2]}[slopes]
        self.K=len(self.slope_cols);self.R=6+self.K
        self.mterms=[(pp,k) for pp in self.mundlak for k in ([1,2] if pp in (2,3) else [2])]
        self.psl=slice(7,7+len(self.pop));off=self.psl.stop
        self.msl=slice(off,off+len(self.mterms));off=self.msl.stop
        self.cresl=slice(off,off)
        self.tsl=slice(off,off+6*self.T);off=self.tsl.stop
        self.scale=slice(off,off+12+self.K);self.G=self.scale.stop;self.dim=self.G+self.U*self.R
        self.ue=np.arange(self.G,self.dim).reshape(self.U,self.R);self.te=np.arange(self.tsl.start,self.tsl.stop).reshape(self.T,6)
        self.layers=[]
        for si in range(2):
            for pp in range(6):self.layers.append(dict(indices=(self.te if si==0 else self.ue)[:,pp],scale=self.scale.start+6*si+pp,centered=True,prior=.7,key='task' if si==0 else 'user',p=pp,col=0))
        for k,col in enumerate(self.slope_cols):self.layers.append(dict(indices=self.ue[:,6+k],scale=self.scale.start+12+k,centered=False,prior=.2,key='slope',p=2,col=col))
        self.pm=np.zeros(self.dim);self.pm[:6]=REFERENCE;self.pm[6]=np.log(.1);self.ps=np.ones(self.dim);self.ps[:6]=2.;self.ps[self.psl]=.35;self.ps[self.msl]=2.
        for j,f in enumerate(self.pop):
            if f[0]==2:self.ps[self.psl.start+j]=1.  # kappa population prior SD 1 as fit_candidate
        # joint direction: equal Word-unit deviation on both clocks -> standardized multipliers
        self.jw=torch.tensor(FEATURE_SD,dtype=DT)
        self.hessian=self.fisher_hessian

    def coefficients(self,x):
        c=torch.zeros((self.ne,8,3),dtype=DT);u=x[self.G:].reshape(self.U,self.R);t=x[self.tsl].reshape(self.T,6)
        c[:,:6,0]=x[:6]+t[self.eti]+u[self.eui,:6];c[:,6,0]=x[6]
        for j,(pp,col) in enumerate(self.pop):c[:,pp,col]=x[self.psl.start+j]
        for j,(pp,k) in enumerate(self.mterms):c[:,pp,0]=c[:,pp,0]+self.between_tensor[self.eui,k-1]*x[self.msl.start+j]
        for l in self.layers:
            if l['centered']:continue
            a=torch.exp(x[l['scale']])*x[l['indices']][self.eui]
            if l['col']=='joint':c[:,2,1]=c[:,2,1]+a*self.jw[0];c[:,2,2]=c[:,2,2]+a*self.jw[1]
            else:c[:,2,l['col']]=c[:,2,l['col']]+a
        return c

    def fisher_hessian(self,x):
        """Conditional-innovation Fisher Gauss-Newton Hessian (as fit_candidate), generalized."""
        c=self.coefficients(torch.tensor(x)).detach().numpy();_,_,local=fisher_evaluate(c,self.fields,*self.pk)
        nf=len(self.fields);fm={tuple(a):i for i,a in enumerate(self.fields)};rows=[];cols=[];vals=[]
        def add(field,j,v):
            rows.extend((np.arange(self.ne)*nf+fm[field]).tolist());cols.extend(np.broadcast_to(j,(self.ne,)).tolist());vals.extend(np.broadcast_to(v,(self.ne,)).tolist())
        for pp in range(7):add((pp,0),pp,1.)
        for j,field in enumerate(self.pop):add(field,self.psl.start+j,1.)
        for j,(pp,k) in enumerate(self.mterms):add((pp,0),self.msl.start+j,self.between[self.ui,k-1])
        for l in self.layers:
            idx=self.ti if l['key']=='task' else self.ui
            if l['centered']:add((l['p'],0),l['indices'][idx],1.)
            else:
                s=np.exp(x[l['scale']]);a=x[l['indices']][idx]
                targets=[(1,FEATURE_SD[0]),(2,FEATURE_SD[1])] if l['col']=='joint' else [(l['col'],1.)]
                for col,w in targets:add((2,col),l['indices'][idx],s*w);add((2,col),l['scale'],s*a*w)
        J=sparse.csr_matrix((vals,(rows,cols)),shape=(self.ne*nf,self.dim))
        H=(J.T@sparse.block_diag(list(local),format='csr')@J).toarray()+np.diag(1/self.ps**2)
        for l in self.layers:
            j=l['scale'];ii=l['indices']
            if l['centered']:H[ii,ii]+=np.exp(-2*x[j])-1;H[j,j]=max(25.,2*np.exp(-2*x[j])*np.dot(x[ii],x[ii])+2*np.exp(2*x[j])/l['prior']**2)
            else:H[j,j]+=max(25.,2*np.exp(2*x[j])/l['prior']**2)
        return (H+H.T)/2,0.
