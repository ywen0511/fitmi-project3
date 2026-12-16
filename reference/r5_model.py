"""P4C: only the learning rate kappa varies with practice.

- population slopes: kappa dose and kappa time only (the tau dose/time and b time population slopes of P3 are removed);
- two separate personal kappa slopes (dose, time), each centered a_u,k ~ N(0, SD_k^2), independent (no correlation term);
- kappa Mundlak (between-user dose/time means on the kappa intercept) and all user/task layers as in P3.
Same likelihood, priors (personal SD prior scale .2, kappa population prior SD 1) and engine code paths as P3C.
"""
import numpy as np
import torch
from scipy import sparse
from common import P2
from fisher_core import fisher_evaluate

class P4C(P2):
    # the engine sets self.pop to kappa+tau+b slopes; this class keeps kappa only
    pop=property(lambda self:[(2,1),(2,2)],lambda self,v:None)
    INIT_LOGSD=np.log(.2)
    def __init__(self,eps,slopes='both',mundlak=(2,)):
        assert slopes=='both'
        super().__init__(eps,slopes,mundlak)
        self.slopes_l=[l for l in self.layers if l['key']=='slope']
        assert [l['col'] for l in self.slopes_l]==[1,2]
        for l in self.slopes_l:l['centered']=True

    def coefficients(self,x):
        c=super().coefficients(x)   # P2 skips centered layers
        for l in self.slopes_l:c[:,2,l['col']]=c[:,2,l['col']]+x[l['indices']][self.eui]
        return c

    def fisher_hessian(self,x):
        c=self.coefficients(torch.tensor(x)).detach().numpy();_,_,local=fisher_evaluate(c,self.fields,*self.pk)
        nf=len(self.fields);fm={tuple(a):i for i,a in enumerate(self.fields)};rows=[];cols=[];vals=[]
        def add(field,j,v):
            rows.extend((np.arange(self.ne)*nf+fm[field]).tolist());cols.extend(np.broadcast_to(j,(self.ne,)).tolist());vals.extend(np.broadcast_to(v,(self.ne,)).tolist())
        for pp in range(7):add((pp,0),pp,1.)
        for j,field in enumerate(self.pop):add(field,self.psl.start+j,1.)
        for j,(pp,k) in enumerate(self.mterms):add((pp,0),self.msl.start+j,self.between[self.ui,k-1])
        for l in self.layers:
            idx=self.ti if l['key']=='task' else self.ui
            if l['key']=='slope':add((2,l['col']),l['indices'][idx],1.)
            else:add((l['p'],0),l['indices'][idx],1.)
        J=sparse.csr_matrix((vals,(rows,cols)),shape=(self.ne*nf,self.dim))
        H=(J.T@sparse.block_diag(list(local),format='csr')@J).toarray()+np.diag(1/self.ps**2)
        for l in self.layers:
            j=l['scale'];ii=l['indices']
            H[ii,ii]+=np.exp(-2*x[j])-1;H[j,j]=max(25.,2*np.exp(-2*x[j])*np.dot(x[ii],x[ii])+2*np.exp(2*x[j])/l['prior']**2)
        return (H+H.T)/2,0.

    def initial(self,state,start=0):
        for l in self.slopes_l:l['centered']=False
        try:x=super().initial(state,start)
        finally:
            for l in self.slopes_l:l['centered']=True
        for l in self.slopes_l:x[l['scale']]=self.INIT_LOGSD
        return x

class P4CW(P4C):
    """P4C with a wider personal-SD prior: half-normal scale .5 (P4C: .2) for both personal kappa slopes. Same otherwise."""
    PRIOR=.5
    def __init__(self,eps,slopes='both',mundlak=(2,)):
        super().__init__(eps,slopes,mundlak)
        for l in self.slopes_l:l['prior']=self.PRIOR
