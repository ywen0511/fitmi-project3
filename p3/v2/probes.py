"""Commit the ordered intervention identities before the first counterfactual."""
from pathlib import Path
import json
import numpy as np
from .data import Cohort,split_rows
from .grid import sha,CFG,DIR
from .planner import candidates,digest,EQUAL

def support(d):
    rows=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
    a=rows.groupby('task').rate.quantile([.2,.5,.8]).unstack().loc[d.ids].values.T
    if not np.isfinite(a).all():raise ValueError('missing support')
    return a

def groups(d,people=None,seed=1701,batch=8):
    rates=support(d)
    selection=d.val if people is None else people
    for week in CFG['probes']['weeks']:
        for label,persons,k in [('warm',selection,5),('cold',selection,0),('support',d.train,5)]:
            for start in range(0,len(persons),batch):
                ids=list(map(int,persons[start:start+batch]))
                keys=[[7101,seed,i,week] for i in ids]
                plans=candidates(keys,week)
                definitions=[]
                for i,key,x in zip(ids,keys,plans):
                    prefix=split_rows(d.rows[i],'visits',k)[0]
                    definitions.append(dict(person=i,history=digest(prefix),week=week,stream=key,order=digest(x),
                        kind=label,prior_actions=digest(EQUAL[:7*week]),clock='test before allocation every 14 days',
                        rates=digest(rates),actions='P2 with training median observations, vary test task zero at decision',
                        past_noise='none',future=[5101,seed,i,0],cohort=d.signature))
                yield week,k,ids,keys,plans,[sha(o) for o in definitions]

def lock(d,people=None,seed=1701):
    ids=[probe for *_,batch in groups(d,people,seed) for probe in batch]
    if len(ids)!=len(set(ids)) or not ids:raise ValueError('duplicate or empty')
    return ids,dict(count=len(ids),digest=sha(ids))

if __name__=='__main__':
    path=DIR/'development.lock'
    locked={role:lock(Cohort(role))[1] for role in ['development','devworld','panel']}
    if path.exists():assert json.loads(path.read_text())==locked
    else:path.write_text(json.dumps(locked,indent=2)+'\n')
    print(locked)
