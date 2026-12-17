"""Chronological batched patient streams. Never use realized future dose, rate or prior."""
import torch,numpy as np
from .data import targets,split_rows
from p3.v1.dynamics import scores


def frame(d,people,short=False):
    streams=[];labels=[]
    for i in people:
        r=d.rows[i]
        prefix,n=split_rows(r)
        keys={int(k):h for h,v in targets(getattr(d,'mask_rows',d.rows)[i]).items() for k in v if not short or h<=5}
        a=r[:max(max(keys,default=-1)+1,n)]
        x=np.zeros((len(a),11))
        x[:,:7]=a[:,[1,2,3,6,8,12,9]]
        x[:n,7:9]=a[:n,4:6]
        x[:n,9]=1
        x[:,10]=1
        streams.append(x)
        for k,h in keys.items():labels.append([len(streams)-1,int(i),h,k,int(r[k,1]),float(r[k,5]),float(r[k,4]),float(r[k,9])])
    return np.stack([np.pad(x,((0,max(map(len,streams))-len(x)),(0,0))) for x in streams]),labels


@torch.no_grad()
def predict(net,d,people,short=False):
    if not hasattr(d,'prediction_frames'):d.prediction_frames={}
    key=(tuple(people),short)
    if key not in d.prediction_frames:d.prediction_frames[key]=frame(d,people,short)
    frames,labels=d.prediction_frames[key]
    device=net.means.device
    a=torch.tensor(frames,dtype=net.means.dtype,device=device)
    scale=torch.tensor(d.scale,dtype=a.dtype,device=device)
    if net.m in (17,18):
        if not hasattr(d,'bank'):
            from .adapter import Bank
            d.bank=Bank(d,net.m)
            d.bank.x=d.bank.x.to(device)
        if not hasattr(d.bank,'idx'):d.bank.idx={}
        if key not in d.bank.idx:d.bank.idx[key]=d.bank.validation(people,frames).to(device)
        lookup=d.bank.idx[key]
    size=len(a)
    ix=torch.arange(size,device=device)*20
    task=torch.arange(20,device=device).repeat(size)
    state=net.zero(task)
    out=a.new_zeros(size,a.size(1),3)
    exposure,count,rates,prior,cross,visit=a.new_zeros(6,size).unbind()
    previous=a.new_zeros(len(task))
    for k in range(a.shape[1]):
        j,v,t,sec,episode,weekday,gap,u,y,reveal,valid=a[:,k].unbind(1)
        valid=valid.bool()
        observed=reveal.bool() & (episode>=0) & valid
        new=v!=visit
        prior=torch.where(new,exposure,prior)
        cross=torch.where(new,rates/(count+5),cross)
        visit=v
        pos=ix+j.long()
        st=tuple(s[pos] for s in state)
        dt=(t-previous[pos]).clamp_min(0)
        updated,mu,sd=net.advance(st,j.long(),sec/60,dt,t,prior,weekday,cross,y,observed,~valid,valid&(episode>=0),d.bank.x[lookup[:,k]] if net.m in (17,18) else None)
        for old,q in zip(state,updated):old.index_copy_(0,pos,q)
        previous[pos]=torch.where(valid&(episode>=0),t,previous[pos])
        out[:,k]=torch.stack([mu,sd,st[-1]],1)
        exposure=exposure+torch.where(reveal.bool(),u,(sec*mu/scale[j.long()]).clamp(0,2.073))*valid
        count=count+observed
        rates=rates+torch.where(observed,y,0.)
    x=out.cpu().numpy()
    rows=[]
    for b,i,h,k,j,y,u,gap in labels:
        mu,sd,seen=x[b,k]
        rows.append([i,h,k,j,y,float(mu),float(sd),u,gap,int(seen==0)])
    return rows


def validate(net,d,people):
    results=scores(predict(net,d,people,True))
    assert set(results)=={'1','5'}
    return tuple(float(np.mean([r[k] for r in results.values()])) for k in ('rmse','crps'))
