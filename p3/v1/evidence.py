"""Restricted evidence ledger and fixed counterfactual checks."""
import json,os
from pathlib import Path
import numpy as np
import torch
from p3.recovery import digest
from .grid import DIR,ROOT,CFG
from .data import split_rows
from .dynamics import future,initialize,predictions
from .neural import Response,features
from .native import vector


def ledger():
    base=Path(os.environ['UCB_PROJ_ENV']).parent
    rows=[]
    jobs=json.loads((DIR/'cells.json').read_text())
    for k,j in jobs.items():
        path=base/'records-r1'/(k+'.json')
        record=json.loads(path.read_text()) if path.is_file() else dict(status='planned')
        row=dict(job=j,record=record)
        if record['status']=='complete':
            stage=base/'revisions'/record['commit']/'runs'/j['stage']
            folder=stage/'export/jobs/0'
            for name in ['provenance','checkpoint','metrics','outcome']:
                row[name]=json.loads((folder/(name+'.json')).read_text())
            assert row['outcome']['state']=='complete'
            assert row['checkpoint']['files']['state.pt']==record['hash']
            if (stage/'upload/manifest.json').exists():row['manifest']=digest(stage/'upload/manifest.json')
        rows.append(row)
    return dict(cells=rows,protocol=CFG,versions=(DIR/'bases.lock').read_text(),
        runtime=(ROOT/'reports/v1/runtime.lock').read_text(),dictionary=(ROOT/'docs/DATA.md').read_text(),
        columns=dict(forecast='person horizon row task observed mean sd exposure gap',
        plans='person rep noise actions tests observed gain task caps unused violations latency S1 S2',
        diversity='person then latent, noisy, reference latent,  reference noisy, repeated process x 128 x 3 x 14 x 10',
        learning='axis and prefix count, frozen and updated states, next-visit prediction and 32-plan contrasts'),
        replay='source scripts/ucb_env.sh --require && "$UCB_PYTHON" scripts/v1_replay.py')


def ablate(model,d,people):
    net=Response(model['name'],model['width'],model['dim']).float()
    net.load_state_dict(model['weights'])
    net.eval()
    rows=[]
    for i in people:
        a=d.rows[i]
        prefix,n=split_rows(a)
        if n==len(a):continue
        x=torch.tensor(np.stack([features(prefix[prefix[:,1]==j]) for j in range(20)]))
        v=vector(model,prefix)
        net.zero_grad()
        z=net(x,torch.arange(20),v)
        z.square().mean().backward()
        grad=float(sum(p.grad.norm() for p in net.adapter.parameters()))
        assert grad>0 and np.isfinite(grad)
        with torch.no_grad():
            removed=net(x,torch.arange(20))
            assert not torch.allclose(z,removed)
        r,total,t=initialize(model,d,prefix)
        plan=np.zeros((2,13))
        plan[:,1]=d.ids[0]
        plan[:,2]=[1,2]
        plan[:,3]=t+np.array([1,7])
        plan[:,6]=[180,15]
        def score(r,x):return float(future(r.copy(),total,t,x,d.mean,d.sd)[1,0])
        def change(col,value):
            q=plan.copy();q[0,col]=value
            return score(r,q)
        altered=r.copy()
        a0=removed.numpy()
        altered[:,:2]=a0[:,:2]
        altered[:,12:22]=a0[:,3:13]
        rows.append(dict(person=int(i),gradient=grad,base=score(r,plan),swap=change(1,d.ids[1]),
            timing=change(3,t+6),rest=change(6,0),removed=score(altered,plan)))
    assert all(any(abs(row[k]-row['base'])>1e-8 for row in rows) for k in ('swap','timing','rest','removed'))
    return rows
