"""Correlated user effects (Task 3), used through the engine's existing hooks when p.cre == 'correlated':
  Problem.prior  -> prior_adjustment(p, x)   (exact; NUTS and the prefit use this)
  VI.kl          -> expected_adjustment(q)   (unbiased Monte Carlo over q: two antithetic draws; VI is only initialization/whitening)

Block: centered user layers listed in p.corr_layers (or several blocks in p.corr_blocks = [dict(layers=..., slice=...)], r8_model) (their values a_u are log-scale deviations, SD s_k = exp(log SD)).
Independent prior per layer  N(0, s_k^2)  is replaced by  a_u ~ MVN(0, S R S),  S = diag(s),  R = L L^T  (correlation Cholesky).
L from unconstrained y (p.cresl, length K(K-1)/2) by Stan's cholesky_corr_constrain (canonical partial correlations z = tanh y),
with its log-Jacobian; prior on R: LKJ(eta) (eta = p.lkj_eta), log density sum_{i>=1} (K-1-i+2(eta-1)) log L_ii (0-based i).
The generic engine prior adds .5 y^2 for y (pm 0, ps 1); it is removed here. y = 0 gives R = I and exactly the independent model.
All terms are negative log densities (objective = negative log posterior).
"""
import torch

def cholesky_corr(y,K):
    """y (K(K-1)/2,) -> L (K,K) lower-triangular with unit-norm rows, and log|Jacobian|."""
    z=torch.tanh(y);rows=[];lj=torch.log1p(-z*z).sum();k=0
    zero=y.new_zeros(())
    for i in range(K):
        row=[];ss=zero
        if i==0:row=[y.new_ones(())]
        else:
            row.append(z[k]);ss=z[k]*z[k];k+=1
            for j in range(1,i):
                lj=lj+.5*torch.log1p(-ss);v=z[k]*torch.sqrt(1-ss);k+=1;row.append(v);ss=ss+v*v
            row.append(torch.sqrt(1-ss))
        row=row+[zero]*(K-len(row));rows.append(torch.stack(row))
    return torch.stack(rows),lj

def _terms(p,x):
    if hasattr(p,'corr_blocks'):return sum(_block(p,x,b['layers'],b['slice']) for b in p.corr_blocks)   # several blocks (r8_model)
    return _block(p,x,p.corr_layers,p.cresl)

def _block(p,x,layers,sl):
    K=len(layers);y=x[sl];L,lj=cholesky_corr(y,K)
    A=torch.stack([x[l['indices']] for l in layers],1)                 # U x K
    s=torch.stack([x[l['scale']] for l in layers])                      # log SDs
    Z=A*torch.exp(-s)[None]
    W=torch.linalg.solve_triangular(L,Z.T,upper=False)                  # L^{-1} z_u
    dL=torch.log(torch.diagonal(L))
    mvn=.5*(W*W).sum()+p.U*(s.sum()+dL.sum())
    indep=(.5*torch.exp(-2*s)*(A*A).sum(0)+p.U*s).sum()
    i=torch.arange(K,dtype=x.dtype);lkj=((K-1-i+2*(p.lkj_eta-1))*dL).sum()
    return mvn-indep-lkj-lj-.5*(y*y).sum()

def prior_adjustment(p,x):return _terms(p,x)

def expected_adjustment(q):
    p=q.p;ng=torch.randn(p.G,dtype=q.mean.dtype);nu=torch.randn(p.U,p.R,dtype=q.mean.dtype)
    return .5*(_terms(p,q.draw(ng,nu))+_terms(p,q.draw(-ng,-nu)))

def correlation_matrix(y,K):
    L,_=cholesky_corr(torch.as_tensor(y),K);return (L@L.T).detach().numpy()
