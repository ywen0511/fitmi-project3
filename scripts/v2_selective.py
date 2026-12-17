"""Reference is upstream batch forward on unpadded event subsequences."""
import os,sys,copy
from p3.v2.devices import free,alone
from p3.v2.selective import Selective
import torch
def test(m,w,n):
    torch.manual_seed(1701)
    layer=Selective(m,w,n).cuda()
    ref=copy.deepcopy(layer.core)
    x=torch.randn(3,5,w,device='cuda')
    x[:,:,0]=torch.tensor([0,.1,30,1,7],device=x.device).log1p()
    valid=torch.tensor([[1,1,1,0,1],[1,0,1,1,1],[1,1,0,1,1]],device=x.device,dtype=torch.bool)
    z=layer.zero(x[:,0])
    ys=[]
    for k in range(5):
        v,u=layer(x[:,k],None,z,None,valid[:,k])
        z=torch.where(valid[:,k,None,None],u,z)
        ys.append(v)
    y=torch.stack(ys,1)[valid].view(3,4,w)
    q=ref(x[valid].reshape(3,4,w))
    print(m,w,float((y-q).detach().abs().max()),flush=True)
    torch.testing.assert_close(y,q,rtol=1e-5,atol=1e-6)
    for net,out in [(layer,y),(ref,q)]:
        opt=torch.optim.SGD(net.parameters(),lr=.001)
        out.square().mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
    for p,r in zip(layer.parameters(),ref.parameters()):torch.testing.assert_close(p,r,rtol=1e-5,atol=1e-6)
if __name__=='__main__':
    if not free():raise SystemExit(75)
    os.environ['CUDA_VISIBLE_DEVICES']=uid=free()[0]
    torch.backends.cuda.matmul.allow_tf32=False
    for w,n in ((64,16),(128,64)):
        if not alone(uid):raise SystemExit(75)
        test(int(sys.argv[1]),w,n)
