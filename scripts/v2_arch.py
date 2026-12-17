"""Cross-check event cells against the pinned PyTorch sequence implementations."""
import numpy as np
import torch
from p3.v2.neural import Patient
def check(m,w,n):
    torch.manual_seed(1701)
    net=Patient(m,w,n,np.ones(20)).double().eval()
    cell=net.transition
    if m in (4,5,19):
        r=(torch.nn.LSTM if m==4 else torch.nn.GRU)(w,w,batch_first=True).double()
        r.load_state_dict({k+'_l0':v for k,v in cell.state_dict().items()})
    else:
        from copy import deepcopy
        r=deepcopy(cell)
    a,b=[torch.optim.SGD(t.parameters(),lr=.001) for t in (cell,r)]
    ids=torch.arange(3)
    state=net.zero(ids)
    captured=[]
    cell.register_forward_hook(lambda module,args,result:captured.append(args))
    delta=[]
    for j,dt in enumerate((0.,1.,30.,.125,7.)):
        y=torch.ones(3,dtype=torch.float64)
        valid=torch.tensor([True,j!=1,j>1])
        nxt,mu,sd=net.advance(state,ids,y*j,y*dt,y*50,y*100,y*4,y,y,valid&(j!=3),y==0,valid)
        args=captured.pop()
        if m in (4,5,19):
            hx=tuple(u.detach()[None] for u in args[1]) if m==4 else args[1].detach()[None]
            expected=r(args[0].detach()[:,None],hx)[0][:,0]
        else:
            lengths=nxt[1][:,:,-1].sum(1).long()
            if m==16:lengths=(lengths+3)//4
            def run(x,k):
                x=x[None,-max(1,int(k)):]
                mask=torch.ones((x.size(1),)*2,dtype=torch.bool).triu(1)
                return r(x.detach(),mask=mask)[0,-1]
            expected=torch.stack([run(x,k) for x,k in zip(args[0],lengths)])
        actual=nxt[0][valid];ref=expected[valid]
        torch.testing.assert_close(actual,ref,rtol=1e-8,atol=1e-9)
        delta.append(float((actual-ref).detach().abs().max()))
        a.zero_grad();b.zero_grad()
        actual.square().mean().backward();ref.square().mean().backward()
        a.step();b.step()
        for p,q in zip(cell.parameters(),r.parameters()):torch.testing.assert_close(p,q,rtol=1e-8,atol=1e-9)
        state=tuple(x.detach() for x in nxt)
    print(torch.__version__,m,w,n,max(delta))
if __name__=='__main__':
    torch.set_num_threads(1)
    for m in [4,5,6,16,19]:
        for w,n in ((64,16),(128,64)):check(m,w,n)
