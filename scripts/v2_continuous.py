"""Independent high-accuracy solution for the installed continuous backbones."""
import torch
from torchdiffeq import odeint
from p3.v2.sequence import backbone
from copy import deepcopy
def reference(net,m,x,h,z,dt):
    span=dt.log1p()[:,None]/4
    if m==10:
        def f(t,y):return net.field(y)*span
    else:
        delta=torch.cat([span,net.channel(x).tanh()-z[:,1:]],1)
        def f(t,y):return torch.bmm(net.field(t,y),delta.unsqueeze(-1)).squeeze(-1)
    y=odeint(f,h,h.new_tensor([0.,1.]),method='dopri5',rtol=1e-10,atol=1e-12)[-1]
    return net.update(x,y) if m==10 else y
if __name__=='__main__':
    torch.set_num_threads(1)
    for m in (10,20):
        for w,n in ((64,16),(128,64)):
            torch.manual_seed(1701)
            net=backbone(m,w,n).double()
            ref=deepcopy(net)
            h=torch.zeros(3,w,dtype=torch.float64)
            z=net.zero(h)
            errs=[]
            for j,gap in enumerate((0.,.1,30.,7.,1.)):
                x=torch.randn_like(h)
                dt=h.new_full((3,),gap);mask=torch.tensor([True,j!=1,j!=2])
                y,u=net(x,h,z,dt,mask)
                v=reference(ref,m,x,h,z,dt)
                errs.append(float((y-v).detach()[mask].abs().max()))
                for model,t in ((net,y),(ref,v)):
                    opt=torch.optim.SGD(model.parameters(),lr=.001)
                    opt.zero_grad();t[mask].square().mean().backward();opt.step()
                for a,b in zip(net.parameters(),ref.parameters()):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
                h=torch.where(mask[:,None],y.detach(),h)
                z=torch.where(mask[:,None],u.detach(),z)
            print(m,w,max(errs))
            assert max(errs)<1e-6
