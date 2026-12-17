import hashlib,json
from pathlib import Path
import numpy as np
from p3.protocol import validate
from p3.sim import plans
from p3.recovery import digest
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'plans/v1'
CFG=json.loads((DIR/'protocol.json').read_text())
RUN=CFG['run']


def library():
    result=list(plans()[:,:7])
    for days in [[0,1,2],[0,3,6],[1,3,5,6],[0,1,2,4,6]]:
        for focus in range(6):
            x=np.zeros((7,10),int)
            for day in days:
                m=180//len(days)
                x[day]=m//15
                x[day,focus]+=m-int(x[day].sum())
            result.append(x)
    assert len({a.tobytes() for a in result})==32
    for a in result:
        assert a.sum()==180
        validate(np.vstack([np.tile(a,(24,1)),np.zeros((14,10))]),integral=True)
    return np.stack(result).tolist()


def build():
    data={k:digest(ROOT/'config'/k) for k in ['data.json','assessment.json','REWARD_SPEC_v3.json','test_noise.json','TWIN_P2_BRIDGE.json']}
    signature=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    config=hashlib.sha256(''.join(digest(DIR/f) for f in ['protocol.json','library.json','bases.lock']).encode()).hexdigest()
    jobs={}
    def add(key,kind,model,seed,deps=(),gpu=False,**settings):
        assert key not in jobs and len(key)+len(RUN)<60
        jobs[key]=dict(id=key,stage=RUN+'-'+key,kind=kind,model=model,seed=seed,
                       dependencies=list(deps),gpu=gpu,inputs=signature,config=config,
                       checkpoint=True,expected=['metrics.json','state.pt','provenance.json','checkpoint.json'],
                       settings=settings,status='planned')
        return key
    ref=add('reference','reference','p0-p2',7101)
    diag=add('posterior-check','diagnostic','p4c',7101)
    panel=[]
    for m in CFG['panel']:
        panel.append(add('panel-'+m,'panel',m,2101,[ref,diag]+(['panel-p4c'] if m=='residual' else []),m!='p4c'))
    select=add('selection','select','rank',2101,panel)
    env=add('environment','environment','winner',3101,[select],True)
    for m in ['chronos','qwen']:
        add('native-'+m,'native',m,1701,[env],True)
    first=[]
    for seed in CFG['training']:
        for m in CFG['twins']:
            mech=m.startswith('p4')
            suffix=m+'-'+str(seed)
            deps=[env]+([] if seed==1701 else ['first-seed'])
            if m in ('chronos','qwen'):deps+=['native-'+m]
            if not mech and seed==1701:
                deps=[add('tune-'+m+'-'+str(w),'tune',m,seed,deps,True,width=w) for w in CFG['neural']['widths']]
            elif not mech:deps+=['fit-'+m+'-1701']
            twin=add('fit-'+suffix,'fit',m,seed,deps,not mech)
            for kind in ['forecast','explain','intervene','learn','diverse','cem']:
                first.append(add(kind+'-'+suffix,kind,m,seed,[env,twin],not mech))
        for restricted in (False,True):
            for policy in CFG['policies']+['random']:
                if policy=='cem' and not restricted:continue
                rl=policy in ('ppo','rppo')
                if not rl and seed!=1701:continue
                key=('library-' if restricted else 'policy-')+policy+'-'+str(seed)
                deps=[env,'fit-p4c-'+str(seed)]+([] if seed==1701 else ['first-seed'])
                if rl:deps=[env,'fit-p4c-'+str(seed),add('train-'+key,'ppo',policy,seed,deps,True,restricted=restricted)]
                first.append(add(key,'policy',policy,seed,deps,rl,restricted=restricted))
        if seed==1701:
            for m in ['population','frozen','s1','s2','exclude-family','disjoint']:
                first.append(add('control-'+m,'control',m,seed,[env,'fit-p4c-1701','cem-p4c-1701']+(['fit-'+n+'-1701' for n in CFG['twins'][3:]] if m=='disjoint' else (['cem-'+n+'-1701' for n in CFG['twins'][1:]] if m in ['s1','s2','exclude-family'] else [])),m=='disjoint'))
            add('first-seed','analysis','first',seed,first.copy()+['native-chronos','native-qwen'])
    add('analysis','analysis','all',6101,list(jobs))
    assert all(set(j['dependencies'])<=jobs.keys() for j in jobs.values())
    return jobs


def plan():
    for name,make in [('library',library),('cells',build)]:
        path=DIR/(name+'.json')
        value=make()
        if path.exists():assert json.loads(path.read_text())==value
        else:path.write_text(json.dumps(value,indent=2)+'\n')
    print(len(value),'V1 cells')
