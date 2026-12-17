"""P4C population prior with a causal task filter and a learned GRU log-rate residual."""
import torch
from .runtime import load

def initialize(net,d):
    if d.role=='inner':
        from .train import choice
        source='inner-14-'+str(choice(dict(model=14,dependencies=['inner-14-'+str(i) for i in range(3)])))
    elif d.role=='panel':source='refit-14'
    else:raise ValueError('fold-specific P4C required')
    m=load(source)['model']
    assert m['preproc']==d.preproc
    net.reference.copy_(m['base'])
    net.centering.copy_(torch.tensor([d.mean.tolist(),d.sd.tolist()]))
    return source

def prior(net,z,task,dt,clock,prior,minutes,y,observe):
    b,d,k,tau,r,q,p,s,t,scale,_,_=net.reference[task].unbind(1)
    phi=(-dt/tau).exp()
    x=phi*z[:,0]
    var=phi.square()*z[:,1]+(1-phi.square())*q*tau*.5
    level=b+x
    lo,hi=torch.zeros_like(x),torch.full_like(x,2.073)
    for _ in range(24):
        mid=(lo+hi)*.5
        pos=60*minutes*(level+d*mid.pow(.3))>mid*scale
        lo,hi=torch.where(pos,mid,lo),torch.where(pos,hi,mid)
    u=torch.where((minutes>0)&(level>0),(lo+hi)*.5,0.)
    mu=level+d*u.pow(.3)
    gain=var/(var+r.square()+(p*mu).square())
    x=x+torch.where(observe,gain*(y-mu),0.)
    var=var*torch.where(observe,1-gain,1.)
    mean,sd=net.centering
    rate=k*(s*(prior.log1p()-mean[0])/sd[0]+t*(clock.log1p()-mean[1])/sd[1]).exp()
    x=x+rate.clamp(6.14421235e-6,4.48168907)*u.sqrt()
    return mu,torch.stack([x,var],1)
