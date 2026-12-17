"""Local frozen vector extraction. Retain only derived states and forecast summaries."""
from functools import lru_cache
import os,time
from pathlib import Path
import torch
import numpy as np
from .grid import DIR
from .runtime import load
from .data import Cohort,split_rows,targets
from p3.v1.dynamics import scores


def path(name):
    repo={'qwen':'Qwen/Qwen3-8B','chronos':'amazon/chronos-2'}[name]
    revision=next(x.split()[1] for x in (DIR/'bases.lock').read_text().splitlines() if x.startswith(repo+' '))
    return Path(os.environ['P3_MODEL_CACHE'])/repo/revision


def backend(c,name,tr,bins):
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
            edges,centers=bins
            series=[','.join(str(int(i)) for i in np.searchsorted(edges,r)) or '?' for r in batch]
            strings=['Rate deciles in chronological order '+r+'. Next decile (0 to 9) =' for r in series]
            x=tok(strings,padding=True,return_tensors='pt').to('cuda')
            h=m.model(**x,use_cache=False).last_hidden_state[:,-1]
            prob=m.lm_head(h)[:,[v[0] for v in ids]].float().softmax(1)
            z=torch.tensor(centers,device='cuda',dtype=torch.float32)
            mean=prob@z
            return h.float(),mean,(prob@(z*z)-mean.square()).clamp_min(1e-6).sqrt()
    return infer



def calibration(d):
    x=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)].rate.to_numpy()
    edges=np.quantile(x,np.arange(1,10)/10)
    idx=np.searchsorted(edges,x)
    return float(x.mean()),(edges,[float(x[idx==i].mean()) for i in range(10)])

def inputs(d):
    rows={(0,0,0):[]}
    for i in np.r_[d.train,d.val]:
        train=i in d.train
        a=d.rows[i] if train else split_rows(d.rows[i])[0]
        for j in range(20):
            y=a[(a[:,1]==j)&(a[:,8]>=0),5]
            for k in range(1,len(y)+1):
                if train and (k-1)%8>=4:continue
                rows[(int(i),j,k)]=y[max(0,k-16):k].tolist()
    return rows

class Backbone:
    def __init__(self,c,name,d):
        self.name=name
        self.revision=path(name).name
        self.calls=self.examples=0
        self.seconds=0.
        self.infer=backend(c,name,*calibration(d))
    @torch.no_grad()
    def __call__(self,series):
        start=time.monotonic()
        h,mu,sd=self.infer(series)
        v=torch.nn.functional.adaptive_avg_pool1d(h[:,None],256).squeeze(1)
        if not (torch.isfinite(v).all() and torch.isfinite(mu+sd).all()):raise ValueError('backbone failure')
        self.seconds+=time.monotonic()-start
        self.calls+=1;self.examples+=len(series)
        return v,mu,sd

def run(c):
    name={17:'chronos',18:'qwen'}[c.job['model']]
    s=c.s
    data={k:Cohort(k) for k in ['inner','panel']}
    contexts={k:inputs(d) for k,d in data.items()}
    for role,d in data.items():
        table=contexts[role]
        group=s.setdefault(role,dict(keys=list(table),vectors=[],pred=[],n=0,split=d.signature))
        keys=group['keys']
        assert keys==list(table)
        if group['n']==len(keys):continue
        model=Backbone(c,name,d)
        bs=128 if name=='qwen' else 512
        for n in range(group['n'],len(keys),bs):
            batch=[table[k] for k in keys[n:n+bs]]
            v,mu,sd=model(batch)
            group['vectors'].append(v.half().cpu())
            group['pred'].append(torch.stack((mu,sd),1).cpu())
            group['n']+=len(batch)
            s.update(examples=s.get('examples',0)+len(batch),step=s.get('step',0)+1,lineage='frozen '+model.revision)
            c.poll()
        del model
        torch.cuda.empty_cache()
    d=data['panel']
    pos={k:j for j,k in enumerate(s['panel']['keys'])}
    forecasts=torch.cat(s['panel']['pred']).numpy()
    rows=[]
    for i in d.val:
        a=d.rows[i]
        prefix,_=split_rows(a)
        for j in targets(a).get(1,[]):
            task=int(a[j,1])
            n=int(((prefix[:,1]==task)&(prefix[:,8]>=0)).sum())
            mu,sd=forecasts[pos[(int(i),task,n)] if n else 0]
            rows.append([int(i),1,int(j),task,float(a[j,5]),float(mu),float(sd),float(a[j,4]),float(a[j,9]),int(not n)])
    s['rows']=rows
    c.finish(dict(native_next_task=scores(rows),valid=len(rows),failures=0,contexts=s['examples'],
        schema='last 16 measured within-task rates, training-only bins and cold fallback, no future action',seconds=c.elapsed()))
