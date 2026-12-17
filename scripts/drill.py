"""Force a safe stop and resume from disk on development-only cases.

Each trial receives a fresh worker namespace and an isolated real Recovery store.
The test changes neither the study grids nor the production recovery generations.
"""
import json,os,runpy,sys,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from p3 import study,control,recovery
from p3.control import checkpoint
from p3.recovery import Recovery
from p3.study import predict,Data

family=sys.argv[1]
root=Path.cwd()
d=Data(False)
# Subsets are disjoint and drawn only from outer training people.
people=[i for i in d.train if len(d.rows[i])>=80]
def covers(i):
    a=d.rows[i]; b=a[a[:,2]>5]; dt=b[:,3]-a[a[:,2]<=5][-1,3]
    return all(np.any((b[:,2]==k)&(b[:,8]>=0)) for k in (6,10)) and all(np.any((dt>=k)&(dt<=k+7)&(b[:,8]>=0)) for k in (14,30))
people=[i for i in people if covers(i)]
assert len(people)>=62
d.val=np.array(people[:12])
d.test=d.cases=np.array(people[12:14])
d.train=np.array(people[14:62])
assert set(d.train).isdisjoint(d.val) and set(d.val).isdisjoint(d.test)
begin=time.monotonic()
config=dict(seed=1701,kind='development',fold=0)
worker=family
cut=1
if family in ('map','neural'):
    config['model']='P4C' if family=='map' else 'GRU'
    worker='train'
if family in ('patch','personal','chronos','qwen'):
    idx=['personal','chronos','qwen','patch'].index(family)
    config.update(json.loads(Path('plans/close-fit.json').read_text())[idx])
    worker='adapt'
    cut=1 if family=='personal' else 2
if family in ('cem','ppo','rppo','equal'):
    config.update(method={'cem':'CEM-MPC','ppo':'masked-PPO','rppo':'recurrent-PPO','equal':'equal'}[family],twin=0)
    worker='evaluate'
if family=='capabilities':
    config['twin']=0
if family=='fixed':
    config['kind']='historical'
script='workers/'+worker+'.py'
with tempfile.TemporaryDirectory(dir='runs') as temp:
    path=Path(temp).resolve()
    source=path/'job.json'
    source.write_text(json.dumps(config))
    def trial(folder,interrupt):
        torch.manual_seed(1701)
        target=path/folder
        target.mkdir(exist_ok=True)
        marker=target/'STOP'
        marker.unlink(missing_ok=True)
        obj=Recovery(config,store=target/'store')
        save=obj.save
        count=0
        def write(*args,**kw):
            nonlocal count
            dest=save(*args,**kw)
            count+=1
            if interrupt and count==cut:
                marker.touch()
            return dest
        obj.save=write
        # Keep the full 24 decisions but two PPO updates and two development cases.
        def short_range(*a):
            if family in ('ppo','rppo') and len(a)==2 and a[1]==20:return range(a[0],2)
            if worker=='evaluate' and len(a)==2 and a[1]==30:return range(a[0],2)
            return range(*a)
        env=dict(P3_EXPORT=str(target),P3_WORK=str(target))
        with patch.dict(os.environ,env),patch.object(study,'Data',lambda dev:d),patch.object(study,'Recovery',lambda job:obj),patch.object(recovery,'Recovery',lambda job:obj),patch.object(sys,'argv',[script,str(source)]):
            try:
                runpy.run_path(script,init_globals={'range':short_range})
            except SystemExit as e:
                assert interrupt and e.code==75 and obj.latest(),(family,e.code)
                return
        assert not interrupt, family
        return target
    first=trial('continuous',False)
    trial('split',True)
    second=trial('split',False)
    def same(a,b):
        if torch.is_tensor(a):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:
                if k not in ('cost','seconds','elapsed'):same(a[k],b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b):same(x,y)
        else:assert a==b,(a,b)
    for f in ['metrics.json','capabilities.json','results.jsonl','state.pt','history.csv','predictions.csv']:
        if not (first/f).exists():continue
        def read(p):
            if f.endswith('.pt'):return torch.load(p/f,weights_only=True)
            if f.endswith('.csv'):return pd.read_csv(p/f).to_dict('records')
            if f.endswith('.jsonl'):return [json.loads(r) for r in (p/f).read_text().splitlines()]
            return json.loads((p/f).read_text())
        same(read(first),read(second))
    print('PASS',family,'exit 75, checkpoint reload and uninterrupted parity',round(time.monotonic()-begin,2))
