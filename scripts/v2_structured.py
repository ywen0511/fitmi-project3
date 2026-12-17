"""Reference outputs from upstream S5 scan or SciPy bilinear discretization of upstream HiPPO."""
import copy
import numpy as np
from scipy.signal import cont2discrete
from p3.v2.structured import *

def reference(net,x,dt):
    s5=upstream()
    step=(1+dt.log1p()[:,None])*net.logD.exp()
    lam=torch.complex(-net.real.exp(),net.imag)
    if net.m==8:
        a,b=zip(*(s5.discretize_zoh(lam,cm(net.B),d) for d in step))
        return s5.apply_ssm(torch.stack(a),torch.stack(b),cm(net.C),net.gate,x)[0]
    p=cm(net.p)
    A=lam.diag()-p[:,None]*p.conj()
    I=torch.eye(net.n,dtype=A.dtype)
    out=[];z=torch.zeros(len(x[0]),net.n,dtype=A.dtype)
    for u,d in zip(x,step):
        v=d[:,None,None]*A/2
        rhs=(I+v)@z[...,None]+d[:,None,None]*cm(net.B)[:,None]*u[:,None,None]
        z=torch.linalg.solve(I-v,rhs).squeeze(-1)
        out.append((cm(net.C)*z).sum(-1).real+u*net.gate)
    # Full sequence cross-check using scipy.signal and transfer into original coordinates
    # for the initialized HiPPO-LegS state.
    with torch.no_grad():
        _,_,_,V,B=s5.make_DPLR_HiPPO(net.n)
        AA=s5.make_HiPPO(net.n)
        zz=np.zeros((len(u),net.n))
        for u,d,ref in zip(x,step,out):
            for j,delta in enumerate(d):
                a,b,*_=cont2discrete((AA,B[:,None],np.eye(net.n),np.zeros((net.n,1))),float(delta),method='bilinear')
                zz[j]=a@zz[j]+b[:,0]*float(u[j])
            val=(cm(net.C).numpy()*(zz@V.conj())).sum(1).real+u.numpy()*net.gate.numpy()
            np.testing.assert_allclose(val,ref.detach().numpy(),rtol=1e-5,atol=1e-6)
    return torch.stack(out)

if __name__=='__main__':
    torch.set_num_threads(1)
    for m in (7,8):
        for w in (64,128):
            torch.manual_seed(1701)
            net=Structured(m,w).double()
            ref=copy.deepcopy(net)
            x=torch.randn(5,w,dtype=torch.float64)
            dt=x.new_tensor([0,.4,1,30,7])
            ok=torch.tensor([True,True,False,True,True])
            z=net.zero(x[:1]);records=[]
            for i,token in enumerate(x):
                val,state=net(token[None],None,z,dt[i:i+1],ok[i:i+1])
                if ok[i]:z=state;records.append(val[0])
            y=torch.stack(records);q=reference(ref,x[ok],dt[ok])
            torch.testing.assert_close(y,q,rtol=1e-5,atol=1e-6)
            for obj,t in ((net,y),(ref,q)):
                opt=torch.optim.SGD(obj.parameters(),lr=.001)
                t.square().mean().backward();opt.step()
            for a,b in zip(net.parameters(),ref.parameters()):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
            print(m,w,float((y-q).detach().abs().max()))
