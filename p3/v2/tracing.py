"""Capture private transition tensors for independent intervention and module replay."""
import numpy as np
import torch
from .loop import pack
from .grid import sha,CFG
from .planner import digest,candidates
from .milestone import history
from .probes import support
from .rescore import check

def fingerprint(x):
    if isinstance(x,torch.Tensor):
        a=x.detach().cpu().contiguous()
        return sha([str(a.dtype),list(a.shape),digest(a.reshape(-1).view(torch.uint8).numpy())])
    if isinstance(x,dict):return sha({k:fingerprint(v) for k,v in x.items()})
    if isinstance(x,(tuple,list)):return sha([fingerprint(v) for v in x])
    if x is None or isinstance(x,(bool,float,int,str)):return sha(x)
    raise ValueError('unsupported trace type')

def snapshot(twin,state,a,day,testing,y):
    calls=[]
    def watch(name):
        def callback(module,args,kwargs,output):
            calls.append(pack(dict(module=name,implementation=type(module).__qualname__,args=args,kwargs=kwargs,output=output)))
        return callback
    hooks=[getattr(twin.net,name).register_forward_hook(watch(name),with_kwargs=True)
            for name in ('task','query','event','transition')]
    try:
        result=twin.event(state,a,day,testing,y)
    finally:
        for hook in hooks:hook.remove()
    check(set(q['module'] for q in calls)=={'task','query','event','transition'},'missing production module')
    data=pack(dict(inputs=(day,testing,y),state=state,plan=a,output=result,calls=calls))
    return result[0],dict(data=data,hashes={k:fingerprint(v) for k,v in data.items()})

@torch.no_grad()
def trace(twin,d,i,seed,poll):
    rates=support(d)
    result=[]
    for w in CFG['probes']['weeks']:
        order=candidates([[7101,seed,i,w]],w)
        base=history(twin,[i],5,w,rates).state
        actions=[twin.f(order[:,j,0]) for j in [0,1]]
        first=twin.f(np.full((1,10),.25))
        record=dict(week=w,person=i,plans=pack(order),state_dimension=sum(x.numel() for x in base),
               parameters=sum(v.numel() for v in twin.net.parameters()),
               context=int(twin.net.context),depth=sum(1 for _ in twin.net.transition.modules()))
        comparisons=[]
        for label,j in [('low',0),('high',2)]:
            y=rates[1:2].copy();y[:,0]=rates[j,0]
            post,measurement=snapshot(twin,base,first,w*7,True,twin.f(y))
            _,rest=snapshot(twin,post,first*0,w*7,False,None)
            outcomes=[snapshot(twin,post,a,w*7,False,None)[1] for a in actions]
            values=twin.values(post,order,w)
            comparisons.append(float(values[0,1]-values[0,0]))
            record[label]=dict(measurement=measurement,rest=rest,actions=outcomes,values=pack(values))
            poll()
        record['contrast_change']=comparisons[1]-comparisons[0]
        check(np.isfinite(record['contrast_change']),'invalid contrast')
        if hasattr(twin,'fresh'):
            record['sensitivity']={}
            for mode in ('remove','permute'):
                twin.ablation=mode
                state=history(twin,[i],5,w,rates).state
                state=twin.event(state,first,w*7,True,twin.f(y))[0]
                counter=twin.values(state,order,w)
                record['sensitivity'][mode]=dict(values=pack(counter),span=float(np.ptp(counter-values)))
                twin.ablation=None
                poll()
        result.append(record)
    return result
