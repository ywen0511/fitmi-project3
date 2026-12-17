"""One exact context index for a single fold and training split."""
import torch
from .native import inputs,Backbone
from .adapter import Bank

def prepare(c,d,m):
    contexts=inputs(d)
    name={17:'chronos',18:'qwen'}[m]
    state=c.s.setdefault('fold_bank',dict(split=d.signature,keys=list(contexts),vectors=[],done=0,calls=0,seconds=0.))
    if state['split']!=d.signature or state['keys']!=list(contexts):raise ValueError('incompatible contexts')
    if state['done']<len(contexts):
        backbone=Backbone(c,name,d)
        batch=128 if m==18 else 512
        for start in range(state['done'],len(contexts),batch):
            rows=[contexts[k] for k in state['keys'][start:start+batch]]
            before=backbone.seconds
            v,_,_=backbone(rows)
            state['vectors'].append(v.half().cpu())
            state['calls']+=1;state['seconds']+=backbone.seconds-before;state['done']+=len(rows)
            c.poll()
        del backbone
        torch.cuda.empty_cache()
        c.poll(milestone=True)
    d.bank=restore(state,d)

def restore(state,d):
    if state['split']!=d.signature:raise ValueError('wrong split')
    bank=object.__new__(Bank)
    bank.index={k:i for i,k in enumerate(state['keys'])}
    bank.x=torch.cat(state['vectors']).float()
    assert state['done']==len(bank.index)==len(bank.x)
    bank.x[0].zero_()
    return bank
