"""Event-by-event patient transitions. State is dynamic even in counterfactual imagination."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .grid import CFG
from .data import split_rows,targets
from .statistical import population
from .runtime import load


class Patient(nn.Module):
    def __init__(self,m,w,context,means):
        super().__init__()
        self.m=m
        self.width=w
        self.context=context
        self.register_buffer('means',torch.as_tensor(means,dtype=torch.float32))
        self.task=nn.Embedding(20,16)
        self.query=nn.Sequential(nn.Linear(16+10+w,w),nn.SiLU(),nn.Linear(w,2))
        self.event=nn.Sequential(nn.Linear(16+14,w),nn.LayerNorm(w),nn.SiLU())
        self.decay=nn.Parameter(torch.full((w,),-4.))
        if m==4:self.transition=nn.LSTMCell(w,w)
        elif m in (5,19,21):self.transition=nn.GRUCell(w,w)
        elif m in (17,18):
            from .adapter import Adapter
            self.transition=Adapter(w)
        elif m in (6,16):
            self.transition=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
            self.position=nn.Parameter(torch.randn(context,w)*.01)
            if m==16:self.patch=nn.Linear(4*w+4,w)
        else:
            from .sequence import backbone
            self.transition=backbone(m,w,context)
        if m==21:
            self.register_buffer('reference',torch.zeros(20,12))
            self.register_buffer('centering',torch.zeros(2,2))
        if m==19:self.missing=nn.Linear(2,1)

    def zero(self,task):
        sz=task.shape
        h=torch.zeros((*sz,self.width),device=task.device,dtype=self.means.dtype)
        if self.m in (6,16):z=h.new_zeros((*sz,self.context,self.width+1))
        elif self.m not in (4,5,17,18,19,21):z=self.transition.zero(h)
        elif self.m==21:z=self.reference[task][:,10:12].clone()
        else:z=h.clone()
        return h,z,self.means[task],torch.zeros_like(task,dtype=h.dtype),torch.zeros_like(task,dtype=h.dtype)

    def advance(self,state,task,minutes,dt,clock,prior,weekday,cross,value,observe,rest,valid,backbone=None):
        # Duration, patient-level exposure and time are supplied before the measurement.
        h,z,previous,age,seen=state
        age=age+dt
        h0=h*torch.exp(-dt.unsqueeze(-1)*F.softplus(self.decay))
        lag=previous
        if self.m==19:
            weight=torch.exp(-F.relu(self.missing(torch.stack([age.log1p(),seen],-1)).squeeze(-1)))
            lag=weight*previous+(1-weight)*self.means[task]
        action=minutes.log1p()
        inputs=torch.cat([self.task(task),torch.stack([action,dt.log1p()/4,clock.log1p()/6,prior.log1p()/6,
            weekday/6,cross,lag,age.log1p()/4,seen,rest.to(h.dtype)],-1)],-1)
        pred=self.query(torch.cat([inputs,h0*(1+action[...,None])],-1))
        if self.m==21:
            from .hybrid import prior as joint
            offset,filtered=joint(self,z,task,dt,clock,prior,minutes,value,observe)
        else:offset=self.means[task]
        mean=F.softplus(pred[...,0]+torch.log(torch.expm1(offset.clamp_min(.01))))
        sd=.005+F.softplus(pred[...,1]-1.6)
        recorded=torch.where(observe,value,mean)
        y=torch.where(rest,torch.zeros_like(mean),recorded)
        innovation=torch.where(observe,value-mean,torch.zeros_like(mean))
        x=self.event(torch.cat([inputs,torch.stack([y,innovation,observe.to(h.dtype),y*action],-1)],-1))
        if self.m==4:
            h1,z1=self.transition(x,(h0,z*torch.exp(-dt[...,None]*F.softplus(self.decay))))
        elif self.m in (5,19,21):
            h1=self.transition(x,h0);z1=filtered if self.m==21 else z
        elif self.m in (17,18):
            h1=self.transition(x,h0,backbone,observe);z1=z
        elif self.m in (6,16):
            token=torch.cat([x,torch.ones_like(mean[...,None])],-1)
            z1=torch.cat([z[:,1:],token[:,None]],1)
            seq=z1[:,:,:-1]+self.position
            mask=z1[:,:,-1]==0
            if self.m==16:
                seq=self.patch(torch.cat([seq.masked_fill(mask[...,None],0),z1[:,:,-1:]],2).flatten(1).reshape(len(x),-1,4*self.width+4))
                mask=mask.reshape(len(x),-1,4).all(-1)
            causal=torch.ones((seq.size(1),seq.size(1)),device=x.device,dtype=torch.bool).triu(1)
            blocked=causal[None] | mask[:,None,:]
            blocked.diagonal(dim1=1,dim2=2).fill_(False)
            h1=self.transition(seq,mask=blocked.repeat_interleave(4,dim=0))[:,-1]
        else:h1,z1=self.transition(x,h0,z,dt,valid)
        updated=(h1,z1,torch.where(rest,previous,recorded),torch.where(rest,age,torch.zeros_like(age)),
                 torch.where(rest,seen,torch.ones_like(seen)))
        return tuple(torch.where(valid.view(-1,*([1]*(u.ndim-1))),u,v) for u,v in zip(updated,state)),mean,sd


def matrix(d,people,context):
    blocks=[];task=[];keys=[];late=0;total=0
    for i in people:
        a=d.rows[i]
        ok=a[:,8]>=0
        ids=a[:,1].astype(int)
        # Completed visits only. History never includes rates of context-only rows.
        _,first,inverse=np.unique(a[:,2],return_index=True,return_inverse=True)
        count=np.r_[0,np.cumsum(ok)][first][inverse]
        cumulative=np.r_[0,np.cumsum(a[:,5]*ok)][first][inverse]
        cross=cumulative/(count+5)
        for j in np.unique(ids):
            indices=np.where((ids==j)&ok)[0]
            if not len(indices):continue
            y=a[indices]
            gap=np.diff(y[:,3],prepend=0.)
            raw=np.column_stack([y[:,6]/60,gap,y[:,3],y[:,7],y[:,12],cross[indices],y[:,5],np.ones(len(y)),y[:,2]])
            total+=len(y);late+=max(0,len(y)-48)
            for stop in range(context,len(y)+context,context):
                segment=raw[stop-context:stop]
                b=np.zeros((context,9),np.float32)
                b[:len(segment)]=segment
                blocks.append(b);task.append(j);keys.append((int(i),int(j),stop-context))
    data=torch.from_numpy(np.stack(blocks))
    assert int(data[:,:,7].sum())==total
    return data,torch.tensor(task),keys,dict(episodes=len(set(k[:2] for k in keys)),targets=total,early=total-late,late=late,
        windows=len(keys),max_day=float(data[:,:,2].max()),max_event=max(k[2] for k in keys))


def sequence(net,data,task,vec=None):
    state=net.zero(task)
    loss=0.;sse=0.;baseline=0.
    valid_count=data[:,:,7].sum()
    # Alternate four revealed measurements with four open-loop predictions.
    # Hide future realized cross-task exposure within each imagined block.
    for k in range(data.shape[1]):
        minutes,gap,t,prior,weekday,cross,y,valid,visit=data[:,k].unbind(1)
        valid=valid.bool()
        reveal=k%8<4
        if reveal:
            frozen_cross=cross
            rolling=prior
        else:
            cross=frozen_cross
            prior=rolling
        lag=state[2]
        state,mu,sd=net.advance(state,task,minutes,gap,t,prior,weekday,cross,y,valid & reveal,~valid,valid,
                                None if vec is None else vec[:,k])
        rolling=prior+(minutes*60*mu.detach()/150).clamp(0,2.073)
        squared=(mu-y).square()
        loss+=((sd.log()+.5*squared/sd.square()+squared*.5)*valid).sum()
        sse+=(squared.detach()*valid).sum()
        baseline+=((lag.detach()-y).square()*valid).sum()
    return loss/valid_count,sse,baseline


def net_for(model,device='cpu'):
    with torch.random.fork_rng(devices=[]):
        net=Patient(model['id'],*model['setting'],model['means']).float()
    net.load_state_dict(model['weights'])
    return net.eval().to(device)


def train(c,d,setting,drill=False):
    import time
    started=time.monotonic()
    s=c.s;m=c.job['model']
    w,context=setting
    means=population(d)
    data,ids,keys,coverage=matrix(d,d.train[:5] if drill else d.train,context)
    validation=c.job['kind']!='refit'
    if validation:v,vi,_,_=matrix(d,d.val[:4] if drill else d.val,context)
    cfg=CFG['neural']
    epochs=2 if drill else cfg['epochs']
    if not validation:epochs=load(c.job['dependencies'][s['config']])['selected']
    if not drill:s['preprocess_seconds']=time.monotonic()-started
    if m in (17,18):
        from .adapter import Bank
        if not hasattr(d,"bank"):d.bank=Bank(d,m)
        lookup=d.bank.training(keys,data)
    c.cuda()
    if m in (17,18):
        lookup=lookup.cuda()
        d.bank.x=d.bank.x.cuda()
    def features(ix):
        return d.bank.x[lookup[ix]] if m in (17,18) else None
    with torch.random.fork_rng(devices=[0]):
        net=Patient(m,w,context,means).float().cuda()
    if m==21:
        from .hybrid import initialize
        s['prior_source']=initialize(net,d)
    data,ids=data.cuda(),ids.cuda()
    if validation:v,vi=v.cuda(),vi.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    if 'weights' in s:net.load_state_dict(s['weights']);opt.load_state_dict(s['optimizer'])
    if 'overfit' not in s and not drill:
        import copy
        clone=copy.deepcopy(net)
        adam=torch.optim.Adam(clone.parameters(),lr=.003)
        probe=data[:16];pid=ids[:16]
        trace=[]
        for step in range(200):
            adam.zero_grad()
            loss,err,persistence=sequence(clone,probe,pid,features(slice(16)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clone.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            if step in [0,49,99,199]:trace.append([step+1,float(loss.detach()),float(err),float(persistence)])
            if step%10==0:c.poll()
        s['overfit']=trace
        del clone,adam
    s.update(coverage=coverage,parameters=sum(p.numel() for p in net.parameters()),lineage='fresh '+d.signature)
    for epoch in range(s.get('epoch',0),epochs):
        net.train()
        if 'order' not in s:s['order']=torch.randperm(len(ids))
        for start in range(s.get('cursor',0),len(ids),256):
            ix=s['order'][start:start+256].cuda()
            opt.zero_grad()
            loss,err,naive=sequence(net,data[ix],ids[ix],features(ix))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if 'gradients' not in s:
                before={k:p.detach().clone() for k,p in net.named_parameters()}
                s['gradients']={k:float(p.grad.norm()) for k,p in net.named_parameters() if p.grad is not None}
            opt.step()
            if 'changes' not in s:s['changes']={k:float((p.detach()-before[k]).norm()) for k,p in net.named_parameters()}
            s.update(loss=float(loss.detach()),norm=float(norm),cursor=start+len(ix),weights=net.state_dict(),
                     optimizer=opt.state_dict(),step=s.get('step',0)+1,examples=s.get('examples',0)+int(data[ix,:,7].sum()))
            c.poll()
        net.eval()
        checkpoint=dict(id=m,setting=setting,means=torch.tensor(means),preproc=d.preproc,
                        weights={k:p.detach().cpu().clone() for k,p in net.state_dict().items()})
        if validation:
            with torch.no_grad():
                if drill:obj=float(sequence(net,v,vi)[0]);crps=obj
                else:
                    from .predict import validate
                    obj,crps=validate(net,d,d.val)
        else:obj=-epoch;crps=0.
        better=obj<s.get('best',1e20)
        s.setdefault('curve',[]).append([epoch+1,s['loss'],obj,crps,s['norm']])
        if better:s.update(model=checkpoint,best=obj,selected=epoch+1,best_crps=crps,stale=0)
        else:s['stale']+=1
        s.update(cursor=0,epoch=epoch+1)
        del s['order']
        c.poll(milestone=True,best=better)
        if validation and epoch+1>=10 and s['stale']>=10:break
    if not drill:
        c.finish(dict(objective=s['best'] if validation else None,crps=s['best_crps'] if validation else None,
            epochs=s['epoch'],selected=s['selected'],steps=s['step'],parameters=s['parameters'],coverage=coverage,
            provisional=validation and s['epoch']==100 and s['stale']<10,seconds=c.elapsed()))
