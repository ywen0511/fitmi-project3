"""Deterministic screen, exact future cell IDs and eligibility-independent slots."""
import json,hashlib
from pathlib import Path
import numpy as np
from p3.recovery import digest
from p3.protocol import validate
from p3.v1.grid import library
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'plans/v2'
CFG=json.loads((DIR/'protocol.json').read_text())
RUN=CFG['run']
NAMES='last mixed-ar boosting lstm gru transformer s4 s5 mamba2 ode-rnn ou p40 p4d p4c mamba3 patchtst chronos2 qwen3-8b gru-d neural-cde p4c-gru'.split()
NEURAL={4,5,6,7,8,9,10,15,16,17,18,19,20,21}
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def registry():
    return [dict(id=i,name=m,role='forecast' if i==1 else 'anchor' if i in CFG['anchors'] else 'competitive',
                 settings=CFG['neural']['configurations'] if i in NEURAL else CFG['vi']['starts'] if 12<=i<=14 else {2:[1,10],3:[100,300],11:[5,20]}.get(i,[0])) for i,m in enumerate(NAMES,1)]
def plans():
    weekly=np.asarray(library(),dtype=int)
    a=[np.tile(w,(24,1)) for w in weekly]
    a.extend(np.vstack([weekly[8+(i+3*(j//3)+j%2)%24] for j in range(24)]) for i in range(16))
    a=np.pad(np.stack(a),((0,0),(0,14),(0,0)))
    assert len({x.tobytes() for x in a})==48
    for x in a:validate(x,integral=True)
    return a.tolist()

def build():
    inputs=sha({p.name:digest(p) for p in sorted((ROOT/'config').glob('*.json'))})
    config=sha([CFG,registry(),plans(),digest(DIR/'ANALYSIS.md'),digest(DIR/'bases.lock'),digest(ROOT/'reports/v2/runtime.lock')])
    jobs={}
    def add(k,kind,model=0,deps=(),gpu=False,seed=1701,**kw):
        assert k not in jobs and len(RUN)+len(k)<60
        jobs[k]=dict(id=k,stage=RUN+'-'+k,kind=kind,model=model,seed=seed,inputs=inputs,config=config,
          dependencies=list(deps),gpu=gpu,checkpoint=True,settings=kw,status='planned')
        return k
    add('audit','audit')
    add('audit-decoding','decode',deps=['audit'],gpu=True)
    add('history','reference')
    add('posterior','diagnostic',14)
    for i in [14,5,4]:
        add('development-'+str(i),'development',i,['posterior'] if i==14 else [],i in NEURAL)
    add('milestone','milestone',deps=['development-14','development-5','development-4'])
    screens=[]
    for row in registry():
        i=row['id']
        deps=['posterior'] if 12<=i<=14 else ['screen-14'] if i==21 else []
        if i in [17,18]:deps=[add('native-'+str(i),'native',i,gpu=True)]
        fits=[add(f'inner-{i}-{j}','inner',i,deps,i in NEURAL,configuration=j) for j in range(len(row['settings']))]
        refit=add(f'refit-{i}','refit',i,fits,i in NEURAL)
        screens.append(add(f'screen-{i}','screen',i,[refit],i in NEURAL))
        if i!=1:add(f'fixed-{i}','fixed',i,[screens[-1]],i in NEURAL)
    add('selection','selection',deps=screens+['milestone'])
    return jobs

def expand(winners):
    slots=[*CFG['anchors'],*winners]
    assert len(winners)==5 and all(i is None or i in g for i,g in zip(winners,CFG['groups']))
    rows={}
    def put(k,**kw):
        assert k not in rows
        rows[k]=kw
    for fold in CFG['folds']:
        for world in ['primary','alternate','disjoint']:
            put(f'f{fold}-world-{world}',fold=fold,world=world,stage='fit')
        for seed in CFG['seeds']:
            prefix=f'f{fold}-s{seed}'
            for slot,m in enumerate(slots):
                for name in ['fit','feedback','history','conditional','explain','intervene','learn','diverse','fixed','updated','frozen','shuffled','universal','state-only','cold','other-task','fork','alternate','disjoint']+(['population'] if m==14 else [])+(['native','remove','permute','swap','timing','rest'] if m in [17,18] else []):
                    put(f'{prefix}-t{slot}-{name}',fold=fold,seed=seed,slot=slot,model=m,stage=name)
            for space in ['free','library','matched']:
                for method in ['equal','random','greedy','cem','ppo','rppo']:
                    for mode in (['fit','parity','sampled','deterministic','prior','credit'] if method in ['ppo','rppo'] else ['evaluate']):
                        put(f'{prefix}-{space}-{method}-{mode}',fold=fold,seed=seed,space=space,method=method,stage=mode)
        put(f'f{fold}-analysis',fold=fold,stage='analysis')
    return rows

def plan():
    for f,h in [(ROOT/'AGENTS.md',CFG['instructions']),(ROOT/'scripts/v2_feedback_gate.py',CFG['gate'])]:
        if digest(f)!=h:raise ValueError('Assignment or checker changed')
    for name,make in [('registry',registry),('plans',plans),('cells',build),('slots',lambda:expand([None]*5))]:
        p=DIR/(name+'.json')
        obj=make()
        if not p.exists():p.write_text(json.dumps(obj,indent=2)+'\n')
        if json.loads(p.read_text())!=obj:raise ValueError('Changed lock '+name)
    print('Screen',len(build()),'expanded slots',len(expand([None]*5)))

def registered():
    jobs=build()
    spec=json.loads((DIR/'diagnostic_extension.json').read_text())
    for seed in spec['seeds']:
        key='nuts-'+str(seed)
        jobs[key]=dict(jobs['posterior'],id=key,stage=RUN+'-'+key,kind='nuts',dependencies=['posterior'],
                       config=sha([jobs['posterior']['config'],spec]),seed=seed,settings=spec)
    parts=json.loads((DIR/"panel_partitions.json").read_text())
    for n in range(7):
        k="panelpart-"+str(n)
        jobs[k]=dict(jobs["fixed-18"],id=k,stage=RUN+"-"+k,kind="partition",settings=dict(part=n),config=sha([jobs["fixed-18"]["config"],parts,n]))
    if (DIR/'expanded.json').is_file():
        from .folds import jobs_for
        jobs.update(jobs_for(json.loads((DIR/'expanded.json').read_text()),jobs['selection']))
    return jobs


# Immutable releases from a rejected replay remain addressable at their original tags.
def release_key(key):
    return key+'-det2' if key in ('f1-s1702-t8-feedback','f1-s1701-t8-feedback','f1-s1701-t8-fork','f0-s1702-t8-feedback','f0-s1702-t8-fork') else key

def stage_name(key):
    return RUN+'-'+release_key(key)
