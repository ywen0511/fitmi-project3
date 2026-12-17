"""End-to-end paired forks. No intervention tag or simulator state reaches the twin."""
import copy,json
import numpy as np
import torch
from p3 import protocol as pr
from p3.cohort import load as cohort_data
from .probes import groups,support,lock
from .loop import generate,pack,assess
from .planner import key,EQUAL
from .grid import DIR
from .runtime import load
from .scheduling import lift
from .milestone import history
from .rescore import check

def clone(t):
    other=copy.copy(t)
    other.events=copy.deepcopy(t.events)
    other.state=copy.deepcopy(t.state)
    return other

def source(e,d,people):
    # Evaluate each authorized source history under the fixed environment scales.
    # Bootstrap membership constrains training only. Do not alter training IDs or weights.
    out=[]
    for i in people:
        if i in e.rows:
            out.append(i)
            continue
        check(e.role=='environment' and d.role=='study' and d.fold==e.fold and i in d.train,
              'outside training support')
        matches=np.flatnonzero(e.origin==i)
        if len(matches):
            out.append(2000+int(matches[0]))
            continue
        rows=d.rows[i].copy()
        raw=d.f.loc[d.f.person==i]
        check(len(raw)==len(rows) and np.array_equal(raw.task.to_numpy(),rows[:,1]),'visit order')
        rows[:,4]=raw.reps.to_numpy()/e.scale[rows[:,1].astype(int)]
        _,first,groups=np.unique(rows[:,2],return_index=True,return_inverse=True)
        dose=np.add.reduceat(rows[:,4],first)
        rows[:,7]=(np.cumsum(dose)-dose)[groups]
        rows[:,10:12]=(np.log1p(rows[:,[7,3]])-e.mean)/e.sd
        e.rows[i]=rows
        out.append(i)
    return out

@torch.no_grad()
def prepare(twin,world,group,seed,rates,poll):
    w,k,people,keys,x,ids=group
    base=history(twin,people,k,w,rates)
    hidden=world.initial(source(world.d,twin.d,people),k=k)
    eps=np.stack([np.random.default_rng([5101,seed,i,0]).standard_normal((183,2,10)) for i in people])
    test=np.full((len(people),10),.25)
    records=[]
    for day in range(w*7+1):
        if not day%14:
            hidden,p=generate(world,hidden,test,day,True,eps[:,day,0])
            records.append(p)
        if day<w*7:
            hidden,p=generate(world,hidden,np.tile(EQUAL[day],(len(people),1)),day,False,eps[:,day,1])
            records.append(p)
        if day%7==0:poll()
    return base,hidden,eps,records

@torch.no_grad()
def continue_path(c,world,group,pre,rates,mode,level):
    w,k,people,keys,x,ids=group
    base,hidden,eps,prior=pre
    t=clone(base)
    t.mode=mode
    size=len(people)
    packet=prior[-1].copy()
    packet['response']=np.tile(rates[1],(size,1))
    packet['response'][:,0]=rates[level,0]
    if mode=='shuffled':
        # Permute the combined high/low pool before the ordinary across-person shift.
        pool=np.repeat([0,2],size)
        rng=np.random.default_rng([9101,c.seed,w,people[0]])
        which=rng.permutation(pool).reshape(2,size)[level//2]
        packet['response'][:,0]=rates[which,0]
    s=c.s.setdefault('active_branch',dict(ids=ids,mode=mode,level=level,next_day=7*w,
                   minutes=pack(np.tile(EQUAL,(size,1,1))),logs=[],measurements=[]))
    check((s['ids'],s['mode'],s['level'])==(ids,mode,level),'wrong continuation')
    if s['next_day']==7*w:
        t.update(packet)
        s['measurement']=pack(packet)
    else:
        hidden=lift(s['hidden'],world.device)
        if t.mech:
            t.state=[tuple(v.numpy() if torch.is_tensor(v) else v for v in row) for row in s['state']]
            t.events=[[v.numpy() for v in seq] for seq in s['events']]
        else:t.state=lift(s['state'],getattr(t.twin,'device','cpu'))
    minutes=s['minutes'].numpy()
    for day in range(s['next_day'],183):
        if day%14==0 and day!=w*7:
            hidden,p=generate(world,hidden,np.full((size,10),.25),day,True,eps[:,day,0])
            t.update(p)
            s['measurements'].append(pack(p))
        if day==182:break
        if day<168 and day%7==0:
            week=day//7
            rng=keys if week==w else [key(c.seed,i,0,week) for i in people]
            a,rounds=t.decision(week,rng,x if week==w else None)
            minutes[:,day:day+7]=a
            s['logs'].append(pack(dict(week=week,executed=a,keys=rng,
                rounds=[dict(values=v['values'],choice=v['choice'],actions=v['actions']) for v in rounds])))
        hidden,p=generate(world,hidden,minutes[:,day],day,False,eps[:,day,1])
        t.update(p)
        s['measurements'].append(pack(p))
        if day%7==6:
            s.update(next_day=day+1,hidden=pack(hidden),state=pack(t.state),events=pack(t.events))
            c.poll()
    for a in minutes:pr.validate(a,integral=True)
    check(len(s['logs'])==24-w,'fork decisions')
    s.update(scores=pack(assess(prior[0]['private'],p['private'])))
    return c.s.pop('active_branch')

def run(c,d,e,twin,world,key):
    mask=d.val[cohort_data()['in_a'][d.val]]
    ids,digest=lock(d,mask,c.seed)
    locked=json.loads((DIR/'fold_probes.lock').read_text())[str(d.fold)][str(c.seed)]
    check(digest==locked,'fork lock')
    reference=load(key.removesuffix('fit')+'feedback',True)
    check(reference['ids']==ids,'wrong validation manifest')
    rates=support(d)
    complete=c.s.setdefault('forks',[])
    for j,group in enumerate(groups(d,mask,c.seed)):
        if j<len(complete):continue
        w,k,people,keys,x,labels=group
        pre=prepare(twin,world,group,c.seed,rates,c.poll)
        block=c.s.setdefault('partial',dict(ids=labels,week=w,cut=k,people=people,prior=pack(pre[-1])))
        for mode in ('updated','frozen','shuffled'):
            for level in (0,2):
                name=mode+str(level)
                if name in block:continue
                path=continue_path(c,world,group,pre,rates,mode,level)
                if mode=='updated':
                    what='low' if not level else 'high'
                    target=reference['blocks'][j]
                    values=[r[what] for r in target['rows']]
                    np.testing.assert_allclose(path['logs'][0]['rounds'][0]['values'].numpy(),values,rtol=1e-6,atol=1e-7)
                    check(torch.equal(path['logs'][0]['executed'],target['details'][what]['actions']),'different delivered week')
                block[name]=path
                c.poll()
        check(torch.equal(block['frozen0']['minutes'],block['frozen2']['minutes']),'withheld information leak')
        complete.append(c.s.pop('partial'))
        c.s.update(step=len(complete),examples=sum(len(v['people'])*6*(24-v['week']) for v in complete))
        c.poll()
    check([p for b in complete for p in b['ids']]==ids,'incomplete fork set')
    effect=torch.cat([b['updated2']['scores']['gain']-b['updated0']['scores']['gain'] for b in complete])
    switches=sum(int((b['updated0']['minutes']!=b['updated2']['minutes']).flatten(1).any(1).sum()) for b in complete)
    c.finish(dict(probes=len(ids),behavioral_changes=switches,effects=np.quantile(effect.numpy(),[0,.25,.5,.75,1]).tolist()))

