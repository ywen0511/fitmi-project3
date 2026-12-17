"""Local frozen vector extraction. Retain only derived states and forecast summaries."""
from functools import lru_cache
import os,time
from pathlib import Path
import torch
import numpy as np
from .grid import DIR
from .runtime import load
from .data import Cohort,split_rows,targets
from .dynamics import scores


def path(name):
    repo={'qwen':'Qwen/Qwen3-8B','chronos':'amazon/chronos-2'}[name]
    revision=next(x.split()[1] for x in (DIR/'bases.lock').read_text().splitlines() if x.startswith(repo+' '))
    return Path(os.environ['P3_MODEL_CACHE'])/repo/revision


def inputs(d):
    rows={(0,0,0):[]}
    for person in np.r_[d.train,d.val,d.test]:
        a=d.rows[person]
        train=person in d.train
        if not train:
            cuts=[len(split_rows(a)[0]),5,10,20]+[len(split_rows(a,'weeks',k)[0]) for k in (2,4,8)]
        for j in range(20):
            idx=np.flatnonzero((a[:,1]==j)&(a[:,8]>=0))
            for n in (range(16,len(idx),16) if train else np.searchsorted(idx,cuts)):
                if n:rows[(int(person),j,int(n))]=a[idx[max(0,n-16):n],5].tolist()
    return rows


def backend(c,name,tr):
    if name=='chronos':
        from chronos import Chronos2Pipeline
        m=Chronos2Pipeline.from_pretrained(str(path(name)),device_map='cpu',local_files_only=True).model.eval()
        c.cuda()
        m=m.cuda()
        hidden=[]
        m.output_patch_embedding.register_forward_pre_hook(lambda module,x:hidden.append(x[0][:,-1]))
        def infer(batch):
            a=torch.full((len(batch),16),float('nan'))
            for i,r in enumerate(batch):
                if r:a[i,-len(r):]=torch.tensor(r)
                else:a[i,-1]=tr
            q=m(context=a.cuda()).quantile_preds[:,:,0]
            return hidden.pop().float(),q.mean(1),q.std(1).clamp_min(.01)
    else:
        from transformers import AutoTokenizer,AutoModelForCausalLM
        tok=AutoTokenizer.from_pretrained(path(name),local_files_only=True,padding_side='left')
        m=AutoModelForCausalLM.from_pretrained(path(name),local_files_only=True,dtype=torch.bfloat16).eval()
        ids=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
        assert all(len(i)==1 for i in ids)
        c.cuda()
        m=m.cuda()
        def infer(batch):
            from .native import bins
            edges,centers=bins()
            series=[','.join(str(int(i)) for i in np.searchsorted(edges,r)) or '?' for r in batch]
            strings=['Rate deciles in chronological order '+r+'. Next decile (0 to 9) =' for r in series]
            x=tok(strings,padding=True,return_tensors='pt').to('cuda')
            h=m.model(**x,use_cache=False).last_hidden_state[:,-1]
            prob=m.lm_head(h)[:,[v[0] for v in ids]].float().softmax(1)
            z=torch.tensor(centers,device='cuda',dtype=torch.float32)
            mean=prob@z
            return h.float(),mean,(prob@(z*z)-mean.square()).clamp_min(1e-6).sqrt()
    return infer


@lru_cache(maxsize=1)
def bins():
    d=Cohort()
    x=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)].rate.to_numpy()
    edges=np.quantile(x,np.arange(1,10)/10)
    idx=np.searchsorted(edges,x)
    return edges,[float(x[idx==i].mean()) for i in range(10)]


@torch.inference_mode()
def extract(c,d,name,inputs):
    keys=list(inputs)
    s=c.s
    s.setdefault('vectors',[])
    s.setdefault('forecasts',[])
    if s.get('examples',0)==len(keys):return
    if name=='qwen':bins()
    infer=backend(c,name,float(d.f[d.f.person.isin(d.train)].rate.mean()))
    bs=128 if name=='qwen' else 512
    for start in range(s.get('examples',0),len(keys),bs):
        batch=[inputs[k] for k in keys[start:start+bs]]
        h,mu,sd=infer(batch)
        # Fixed contiguous channel pooling preserves 256 distinct representation coordinates.
        v=torch.nn.functional.adaptive_avg_pool1d(h[:,None],256).squeeze(1)
        assert torch.isfinite(v).all() and torch.isfinite(mu+sd).all()
        s['vectors'].append(v.half().cpu())
        s['forecasts'].append(torch.stack([mu,sd],1).cpu())
        s.update(examples=start+len(batch),step=len(s['vectors']),lineage='frozen '+path(name).name)
        c.poll()


def key(a,j):
    n=int(((a[:,1]==j)&(a[:,8]>=0)).sum())
    return (int(a[0,0]),j,n) if n else (0,0,0)


def run(c):
    d=Cohort()
    name=c.job['model']
    data=inputs(d)
    s=c.s
    extract(c,d,name,data)
    idx={k:i for i,k in enumerate(data)}
    s['keys']=list(data)
    out=torch.cat(s['forecasts']).numpy()
    rows=[]
    for i in d.test:
        a=d.rows[i]
        prefix,_=split_rows(a)
        for j in targets(a).get(1,[]):
            task=int(a[j,1])
            k=key(prefix,task)
            if k==(0,0,0):continue
            mu,sd=out[idx[k]]
            rows.append([int(i),1,int(j),task,float(a[j,5]),float(mu),float(sd)])
    s['rows']=rows
    c.finish(dict(native_next_task=scores(rows),valid=len(rows),failures=0,contexts=len(data),
        schema='last 16 within-task observations, no supplied future action, observed tasks only',seconds=c.elapsed()))


@lru_cache(maxsize=2)
def table(name):
    s=load('native-'+name)
    return {k:i for i,k in enumerate(s['keys'])},torch.cat(s['vectors']).float()


def representations(name,keys):
    index,v=table(name)
    return v[[index[k] if k[2] else 0 for k in keys]]


def vector(model,a):
    return representations(model['name'],[key(a,j) for j in range(20)])
