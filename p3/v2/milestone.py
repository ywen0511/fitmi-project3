"""Blinded feedback gate, evaluated on the same production paths used at rollout."""
import json,os,sys,subprocess,tempfile,time,copy
from pathlib import Path
import torch
import numpy as np
from .grid import stage_name,CFG,ROOT,DIR,RUN,sha
from .runtime import load,digest
from .data import Cohort
from .recurrent import Recurrent
from .mechanism import Mechanism
from .probes import groups,lock,support
from .loop import Tracker,trajectory,pack,EQUAL
from .planner import fixtures

def restored(key):
    return Path(os.environ['V2_ROOT'])/'restored'/(stage_name(key))/'jobs/0/state.pt'

def checker(expected,trace,path,locked):
    assert locked==dict(count=len(expected),digest=sha(expected))
    script=ROOT/'scripts/v2_feedback_gate.py'
    assert digest(script)==CFG['gate']
    with tempfile.TemporaryDirectory() as td:
        a,b=Path(td)/'ids.json',Path(td)/'trace.jsonl'
        a.write_text(json.dumps(expected))
        b.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in trace))
        call=subprocess.run([sys.executable,str(script),str(a),str(b),str(path)],capture_output=True,text=True)
        if call.returncode:
            if call.stderr.strip()!='REJECT: no detectable change in relative plan values':raise ValueError('gate integrity')
            return dict(json.loads(call.stdout),passed=False)
        return dict(json.loads(call.stdout),passed=True)

def history(twin,people,k,w,rates):
    t=Tracker(twin,people,k)
    n=len(people)
    for day in range(w*7):
        for test in ([True,False] if day%14==0 else [False]):
            a=np.full((n,10),.25) if test else np.tile(EQUAL[day],(n,1))
            t.update(dict(day=day,test=test,minutes=a,response=np.where(a>0,rates[1],0.)))
    return t

@torch.no_grad()
def branch(base,w,keys,plans,rates,name):
    # No access to oracle data downstream of the public event interface.
    t=copy.copy(base)
    t.events=[list(x) for x in base.events]
    y=np.tile(rates[1],(len(keys),1))
    y[:,0]=rates[0 if name.endswith('low') else 2,0]
    private=1. if name.startswith('private') else 0.
    packet=dict(day=7*w,test=True,minutes=np.full_like(y,.25),response=y,
                private=np.full_like(y,private),future=np.full_like(y,-private))
    t.update(packet,withhold=name.startswith('frozen'))
    a,logs=t.decision(w,keys,plans)
    state=np.stack([v[3] for v in t.state]) if t.mech else t.state[0].cpu().numpy()
    return logs[0]['values'],pack(dict(state=state,actions=a,winners=np.stack([l['actions'] for l in logs]),
                                      second=logs[1]['values']))

@torch.no_grad()
def probes(twin,d,key,save,poll,people_mask=None,seed=1701,expected=None):
    ids,locked=lock(d,people_mask,seed)
    if expected is None:expected=json.loads((DIR/'development.lock').read_text())[d.role]
    if locked!=expected:raise ValueError('probe digest mismatch')
    file=restored(key);fit=digest(file)
    rates=support(d)
    blocks=save.setdefault('blocks',[])
    for j,(w,k,people,keys,x,labels) in enumerate(groups(d,people_mask,seed)):
        if j<len(blocks):continue
        t=history(twin,people,k,w,rates)
        rows=[dict(probe=id,checkpoint=fit) for id in labels]
        details={}
        for prefix in ('','replay_','private_','frozen_'):
            if prefix=='replay_':t=history(twin,people,k,w,rates)
            for level in ('low','high'):
                name=prefix+level
                v,result=branch(t,w,keys,x,rates,name)
                for row,scores in zip(rows,v):row[name]=scores.tolist()
                details[name]=result
                if prefix in ('private_','replay_'):
                    for field in ('actions','winners'):
                        assert torch.equal(result[field],details[level][field])
                poll()
        assert torch.equal(details['frozen_low']['actions'],details['frozen_high']['actions'])
        blocks.append(dict(week=w,keys=keys,rows=rows,details=details))
        poll()
    trace=[r for b in blocks for r in b['rows']]
    output=checker(ids,trace,file,locked)
    delta=np.array([np.subtract(r['high'],r['low']) for r in trace])
    changed=sum(int((b['details']['high']['actions']!=b['details']['low']['actions']).flatten(1).any(1).sum()) for b in blocks)
    ranks=sum(int(not np.array_equal(np.argsort(r['low']),np.argsort(r['high']))) for r in trace)
    save.update(ids=ids,locked=locked)
    return dict(output,action_changes=changed,rank_changes=ranks,span=np.quantile(np.ptp(delta,axis=1),[0,.25,.5,.75,1]).tolist(),checkpoint=fit)

def run(c):
    torch.set_num_threads(3)
    s=c.s
    d=Cohort('development')
    e=Cohort('devworld')
    assert not set(e.train)&set(d.train)
    metrics=dict(fixtures=fixtures())
    world=Recurrent(load('development-4',True)['model'],e,'cpu',torch.float64)
    for m in [5,14,4]:
        key='development-'+str(m)
        model=load(key,True)['model']
        twin=Mechanism(model,d) if m==14 else world if m==4 else Recurrent(model,d,'cpu',torch.float64)
        obj=s.setdefault(key,{})
        if m!=4 and 'trajectory' not in obj:
            obj['trajectory']=trajectory(world,twin,list(map(int,d.val[[0,1,-1]])),checkpoint=c.poll)
            c.poll(milestone=True)
        if 'gate' not in obj:
            obj['gate']=probes(twin,e if m==4 else d,key,obj,c.poll)
            c.poll(milestone=True)
        metrics[key]=obj['gate']
    s['step']=sum(len(s[key]['ids']) for key in c.job['dependencies'])
    c.finish(metrics)
