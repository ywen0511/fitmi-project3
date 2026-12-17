"""Masked task-history encoders with two learned action-driven memory channels."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .grid import CFG
from .runtime import load
from .data import split_rows

def features(a):
    x=np.zeros((16,9),np.float32)
    r=a[a[:,8]>=0][-16:]
    if len(r):
        x[-len(r):]=np.column_stack([r[:,5],r[:,4],np.log1p(r[:,6])/5,np.log1p(r[:,9]),
            r[:,10:12],r[:,12]/6,np.log1p(r[:,2])/5,np.ones(len(r))])
    return x


class Response(nn.Module):
    def __init__(self,name,w,dim=0):
        super().__init__()
        self.name=name
        self.task=nn.Embedding(20,w)
        self.pos=nn.Parameter(torch.randn(16,w)*.02)
        self.first=nn.Linear(36 if name=='patchtst' else 9,w)
        if name in ('transformer','patchtst'):
            layer=nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,batch_first=True,norm_first=True)
            self.net=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        elif name=='mamba3':
            from p3.mamba import Mamba3
            self.net=Mamba3()
        else:self.net=nn.GRU(w,w,2,batch_first=True)
        if dim:self.adapter=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,w),nn.SiLU(),nn.Linear(w,w))
        self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,14))
    def forward(self,x,task,embedding=None):
        mask=x[:,:,-1]==0
        if self.name=='patchtst':
            mask=mask.reshape(-1,4,4).all(-1)
            x=x.reshape(-1,4,36)
        mask[:,-1]=False
        v=self.task(task)
        h=self.first(x)+v[:,None]+self.pos[:x.size(1)]
        h=h.masked_fill(mask[:,:,None],0)
        if self.name in ('transformer','patchtst'):z=self.net(h,src_key_padding_mask=mask)[:,-1]
        elif self.name=='mamba3':
            z=self.net(h.reshape(len(h),16,-1,16).transpose(1,2).reshape(-1,16,16)).reshape(len(h),-1)+v
        else:z=self.net(h)[0][:,-1]+v
        if embedding is not None:z=z+self.adapter(embedding)
        a=self.head(z)
        q=a.tanh()
        return torch.stack([F.softplus(a[:,0]),F.softplus(a[:,1]-2),F.softplus(a[:,2]-1)+.01,
            1+10*F.softplus(a[:,3]),5+80*F.softplus(a[:,4]),.1*q[:,5],.04*q[:,6],q[:,7],q[:,8],
            q[:,9],q[:,10],.5*q[:,11],.5*q[:,12],F.softplus(a[:,13]-3)],1)


def response(z,f):
    b,d,s,t1,t2,g1,g2,u,v,h,l,i,j,process=z[:,:,None].unbind(1)
    elapsed,gap,minutes,time=f[:,:,:4].unbind(2)
    a=minutes.log1p()
    fast=g1*a*(1+(u*a+h*gap.log1p()).tanh())
    slow=g2*a.sqrt()*(1+(v*a+l*time.log1p()/5).tanh())
    diff=elapsed[:,:,None]-elapsed[:,None,:]
    def channel(t,init,incr):
        memory=torch.exp(-diff.clamp_min(0)/t[:,:,None]).tril(-1)
        return init*torch.exp(-elapsed/t)+(memory*incr[:,None,:]).sum(2)
    level=b+channel(t1,i,fast)+channel(t2,j,slow)
    dose=(minutes*60/f[:,:,4].clamp_min(1)*level.detach()).clamp(0,2.073)
    for _ in range(5):
        dose=(minutes*60/f[:,:,4].clamp_min(1)*(level.detach()+d.detach()*dose**.3)).clamp(0,2.073)
    return level+d*dose**.3,(s.square()+process.square()*(1-(-elapsed/t1).exp())).sqrt()


def windows(d,people,residual=None):
    xx=[];ff=[];tasks=[];keys=[]
    from p3.study import history
    for person in people:
        a=d.rows[person]
        for task in np.unique(a[:,1]).astype(int):
            r=a[(a[:,1]==task)&(a[:,8]>=0)]
            for start in range(0,len(r),16):
                p=r[:start];y=r[start:start+16]
                t=p[-1,3] if len(p) else 0.
                f=np.zeros((16,7),np.float32)
                f[:len(y)]=np.column_stack([y[:,3]-t,np.diff(y[:,3],prepend=t),y[:,6]/60,y[:,3],
                    np.full(len(y),d.scale[task]),y[:,5],np.ones(len(y))])
                if residual is not None:
                    pred=history(r[:start+len(y)],residual['base'].numpy(),start,d.mean,d.sd)[0][start:,0]
                    f[:len(y),5]-=pred
                xx.append(features(p));ff.append(f);tasks.append(task);keys.append((int(person),int(task),start))
    return torch.tensor(np.array(xx)),torch.tensor(tasks),torch.tensor(np.array(ff)),keys


def unpack(model,d,a):
    if "_validation" in model:return model["_validation"][int(a[0,0])]
    if '_net' not in model:
        with torch.random.fork_rng(devices=[]):
            net=Response(model['name'],model['width'],model['dim']).float()
            net.load_state_dict(model['weights'])
            model['_net']=net.eval()
    x=torch.tensor(np.stack([features(a[a[:,1]==j]) for j in range(20)]))
    vec=None
    if model['dim']:
        from .native import vector
        vec=vector(model,a)
    with torch.no_grad():return model['_net'](x,torch.arange(20),vec).numpy()


def encode(model,d,a,update,draw):
    z=unpack(model,d,a if update else a[:0])
    if 'residual' in model:
        from .dynamics import initialize
        r,total,t=initialize(model['residual'],d,a,update,draw)
        r[:,0]+=z[:,0]-.7
    else:
        r=np.zeros((20,24))
        r[:,0:2]=z[:,:2];r[:,3]=z[:,3];r[:,4]=z[:,2]
        r[:,5]=2*z[:,13]**2/z[:,3];r[:,9]=d.scale;r[:,11]=z[:,13]**2
        total=a[:,4].sum();t=a[-1,3] if len(a) else 0.
        if draw is not None:r[:,0]+=draw.normal(size=20)*z[:,2]/np.sqrt(1+np.bincount(a[:,1].astype(int),minlength=20))
    r[:,12:22]=z[:,3:13]
    return r,total,t


def save_net(net,name,width,dim,residual,d):
    model=dict(name=name,width=width,dim=dim,weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},preproc=d.preproc)
    if residual is not None:model['residual']=residual
    return model


def fit(c,d,name,small=False):
    from .dynamics import predictions,criterion
    s=c.s
    if s.get("trained"):return s["model"]
    cfg=CFG['neural']
    if c.job['kind']=='fit' and c.seed==1701:
        winner=min((load(k) for k in c.job['dependencies']),key=lambda a:a['metrics']['criterion'])
        s.update(winner)
        s.pop('trained',None)
        s.pop('peak',None)
        s['lineage']='selected seed 1701 training checkpoint'
        return s['model']
    width=c.job['settings'].get('width',64)
    if c.job['kind']=='fit':width=load('fit-'+name+'-1701')['model']['width']
    residual=load('panel-p4c')['model'] if name=='residual' else None
    x,t,f,keys=windows(d,d.train[:3] if small else d.train,residual)
    dim=0;emb=None
    if name in ('chronos','qwen'):
        from .native import representations
        emb=representations(name,keys)
        dim=emb.size(-1)
    s['coverage']=dict(windows=len(x),observations=int(f[:,:,6].sum()),late=int(sum(f[i,:,6].sum().item() for i,k in enumerate(keys) if k[2]>=48)),
                       episodes=len(set(k[:2] for k in keys)),max_index=max(k[2] for k in keys))
    people=d.val[:5] if small else d.val
    prefix=[split_rows(d.rows[i])[0] for i in people]
    vx=torch.tensor(np.stack([features(a[a[:,1]==j]) for a in prefix for j in range(20)]))
    if dim:
        from .native import vector
        validation_emb=torch.cat([vector(dict(name=name),a) for a in prefix])
    c.cuda()
    vx=vx.cuda();vt=torch.arange(20,device="cuda").repeat(len(people))
    with torch.random.fork_rng(devices=[0]):
        net=Response(name,width,dim).float().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    if 'net' in s:
        net.load_state_dict(s['net']);opt.load_state_dict(s['opt'])
    x,t,f=x.cuda(),t.cuda(),f.cuda()
    if dim:emb=emb.cuda();validation_emb=validation_emb.cuda()
    for epoch in range(s.get('epoch',0),2 if small else 100):
        if s.get('stale',0)>=10:break
        if 'order' not in s:s['order']=torch.randperm(len(x))
        for start in range(s.get('cursor',0),len(x),256):
            idx=s['order'][start:start+256].cuda()
            z=net(x[idx],t[idx],emb[idx] if dim else None)
            y,sd=response(z,f[idx])
            if residual is not None:y=y-.7-z[:,1,None]*(f[idx,:,2]*60/f[idx,:,4].clamp_min(1)*y.detach()).clamp(0,2.073)**.3
            target,mask=f[idx,:,5],f[idx,:,6]
            loss=((sd.log()+.5*((target-y)/sd)**2+.5*(target-y)**2)*mask).sum()/mask.sum()
            opt.zero_grad()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            s.update(loss=float(loss.detach()),norm=float(norm),net=net.state_dict(),opt=opt.state_dict(),cursor=start+len(idx),step=s.get('step',0)+1,examples=s.get('examples',0)+int(mask.sum()))
            c.poll()
        model=save_net(net,name,width,dim,residual,d)
        people=d.val[:5] if small else d.val
        if len(people):
            with torch.no_grad():
                z=net(vx,vt,validation_emb if dim else None).cpu().numpy().reshape(len(people),20,-1)
                model["_validation"]=dict(zip(people,z))
        val=criterion(list(predictions(model,d,people)))
        model.pop("_validation",None)
        model.pop('_net',None)
        s.setdefault('curve',[]).append([epoch+1,s['loss'],val,s['norm']])
        better=val<s.get('best',float('inf'))
        if better:s.update(best=val,selected=epoch+1,model=model,stale=0)
        else:s['stale']=s.get('stale',0)+1
        s.update(epoch=epoch+1,cursor=0)
        del s['order']
        c.poll(milestone=True,best=better)
    return s['model']
