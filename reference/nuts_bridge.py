"""NumPyro NUTS bridge to the unchanged FitMi value/gradient target.

VI provides only a fixed affine preconditioner. No Gaussian approximation is
substituted for the sampling target. No truth files or simulator imports.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ['JAX_PLATFORMS']='cpu'
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import numpy as np
import torch
import jax
jax.config.update('jax_enable_x64',True)
from scipy.stats import norm,rankdata
from numpyro.diagnostics import split_gelman_rubin,effective_sample_size

class AffineTarget:
    def __init__(self,problem,posterior):
        self.problem=problem;self.G=problem.G;self.R=problem.R;self.U=problem.U
        with torch.no_grad():
            self.mean=posterior.mean.numpy().copy()
            self.L,self.Us,self.C=[a.numpy().copy() for a in posterior.moments()[:3]]
    def decode(self,z):
        z=np.asarray(z,dtype=np.float64);zg=z[:self.G];zu=z[self.G:].reshape(self.U,self.R)
        return self.mean+np.r_[self.L@zg,(self.C@zg+np.einsum('uij,uj->ui',self.Us,zu)).ravel()]
    def pullback(self,g):
        gu=np.asarray(g[self.G:]).reshape(self.U,self.R)
        return np.r_[self.L.T@g[:self.G]+np.einsum('uig,ui->g',self.C,gu),np.einsum('uij,ui->uj',self.Us,gu).ravel()]
    def __call__(self,z):
        value,gradient=self.problem.objective(self.decode(z))
        # Fixed nonsingular affine Jacobian is constant in z, so omitted.
        return value,self.pullback(gradient)

def potential_from_value_and_grad(evaluate,dimension):
    spec=(jax.ShapeDtypeStruct((),np.float64),jax.ShapeDtypeStruct((dimension,),np.float64))
    def host(z):
        value,grad=evaluate(np.asarray(z,dtype=np.float64))
        return np.asarray(value,dtype=np.float64),np.asarray(grad,dtype=np.float64)
    def call(z):return jax.pure_callback(host,spec,z)
    @jax.custom_vjp
    def potential(z):return call(z)[0]
    def forward(z):
        value,grad=call(z)
        return value,grad
    def backward(grad,cotangent):return (cotangent*grad,)
    potential.defvjp(forward,backward)
    return potential

def rank_diagnostics(draws):
    """Draws have shape(chain,draw,parameter); rank and folded split Rhat."""
    x=np.asarray(draws);assert x.ndim==3 and x.shape[0]>=2 and x.shape[1]>=8
    # Split first, then rank transform; dropping a middle draw if count is odd.
    n=x.shape[1]//2;split=np.concatenate([x[:,:n],x[:,-n:]],axis=0)
    def ranks(values):
        flat=values.reshape(-1,values.shape[-1]);r=rankdata(flat,axis=0,method='average')
        return norm.ppf((r-.375)/(len(flat)+.25)).reshape(values.shape)
    from numpyro.diagnostics import gelman_rubin
    z=ranks(split);folded=ranks(abs(split-np.median(split,axis=(0,1))))
    rhat=np.maximum(gelman_rubin(z),gelman_rubin(folded))
    bulk=effective_sample_size(z)
    lo,hi=np.quantile(x,[.05,.95],axis=(0,1))
    tail=np.minimum(effective_sample_size((split<=lo).astype(float)),effective_sample_size((split>=hi).astype(float)))
    return dict(rhat=np.asarray(rhat),bulk_ess=np.asarray(bulk),tail_ess=np.asarray(tail))
