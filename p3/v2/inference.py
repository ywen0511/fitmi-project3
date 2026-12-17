"""Paired estimates from restored individual records, separated by fold and endpoint."""
import json
from collections import defaultdict
import numpy as np
from .grid import CFG,DIR,registered
from .analysis import paired,relation,estimate,indices
from .runtime import load
from .selection import receipt
from .rescore import check
from .folds import cohort

def gains(s,people,field='gain'):
    out={}
    for t in s['trajectories']:
        for i,x in zip(t['people'],t['scores'][field].tolist()):
            check((i,t['rep']) not in out,'duplicate trajectory')
            out[i,t['rep']]=x
    check(set(out)=={(i,r) for i in people for r in range(8)},'unpaired outcomes')
    return np.array([[out[i,r] for r in range(8)] for i in people])

def policies(s,people):
    check([t['rep'] for t in s['paths']]==list(range(8)),'missing policy replicate')
    check(all(t['ids']==people for t in s['paths']),'policy order')
    return np.stack([t['batch']['gain'].numpy() for t in s['paths']],1)

def errors(rows,horizon):
    by=defaultdict(list)
    for i,h,k,j,y,mu,*_ in rows:
        if h==horizon:by[i].append((mu-y)**2)
    return {i:float(np.mean(v)) for i,v in by.items()}

def capabilities(stage,s):
    rows=s['records']
    if stage=='learn':
        out=defaultdict(dict)
        for v in rows:
            if v['eligible']:
                out[v['axis']+str(v['limit'])][v['person']]=v['updated']['regret']-v['frozen']['regret']
        return out
    if stage=='explain':
        return dict(direction={v['person']:1-v['metrics']['correct']/v['metrics']['directions'] for v in rows if v['metrics']['directions']},
                    recovery={v['person']:v['metrics']['recovery'] for v in rows})
    if stage=='intervene':
        return dict(regret={v['person']:v['metrics']['regret'] for v in rows},
                    contrast={v['person']:v['metrics']['contrast'] for v in rows})
    if stage=='diverse':
        return dict(simulated_crps={v['person']:float(np.mean(v['simulated']['measured']['crps'])) for v in rows})
    raise ValueError('capability type')

def compute(fold):
    d=cohort('study',fold,True)
    people=list(map(int,d.cases))
    seeds=CFG['seeds']
    jobs=registered()
    grid=json.loads((DIR/'expanded.json').read_text())
    def ready(k):
        check(not grid[k]['exclusion'],'unsupported lineage')
        receipt(k)
        return load(k,True)
    out=dict(contrasts={},associations={},policies={},excluded={},controls={})
    errors_by_stage=defaultdict(dict)
    results={};model_ids={}
    primary=grid[f'f{fold}-world-primary']['model']
    for slot in range(10):
        def ident(seed,stage):return f'f{fold}-s{seed}-t{slot}-{stage}'
        r=grid[ident(1701,'updated')]
        if r['exclusion']:
            out['excluded'][str(slot)]=r['exclusion']
            continue
        evidence=[ready(ident(seed,'feedback'))['metrics']['feedback']['passed'] for seed in seeds]
        if not all(evidence):
            out['excluded'][str(slot)]='failed a fold-specific feedback check'
            continue
        def collect(stage):
            return np.stack([gains(ready(ident(seed,stage)),people) for seed in seeds],1)
        model_ids[slot]=r['model']
        results[slot]=a=collect('updated')
        metrics=out['contrasts'][str(slot)]={}
        controls=['frozen','shuffled','universal','state-only','cold','alternate']
        if r['model'] in (17,18):controls+=['remove','permute','swap','timing','rest']
        for stage in controls:metrics[stage]=paired(a,collect(stage),fold)
        for stage in ('conditional','history'):
            datasets=[ready(ident(seed,stage))['rows'] for seed in seeds]
            for h in (1,5,14,30):
                by=[errors(rows,h) for rows in datasets]
                check(all(set(v)==set(by[0]) for v in by),'forecast mask changed by seed')
                errors_by_stage[stage+'-'+str(h)][slot]={i:float(np.mean([v[i] for v in by])) for i in people if i in by[0]}
        for stage in ('explain','intervene','learn','diverse'):
            by=[capabilities(stage,ready(ident(seed,stage))) for seed in seeds]
            for name in by[0]:
                mask=set.intersection(*(set(v[name]) for v in by))
                errors_by_stage[stage+'-'+name][slot]={i:float(np.mean([v[name][i] for v in by])) for i in mask}
    check(len(results)>0,'no supported scheduling results')
    common=set(people)
    for stage,models in errors_by_stage.items():
        if stage.startswith(('history-','conditional-')):
            for v in models.values():common&=set(v)
    for stage,models in errors_by_stage.items():
        check(set(models)==set(results),'missing capability')
        for label,keep in [('all',list(results)),('without-generator',[s for s in results if model_ids[s]!=primary])]:
            if not keep:
                out['excluded'][stage+'-'+label]='no models after generator exclusion'
                continue
            mask=set.intersection(*(set(models[s]) for s in keep))
            masks={'eligible':mask}
            if stage.startswith(('history-','conditional-')):masks['intersection']=common
            for group,active in masks.items():
                name='-'.join([stage,label,group])
                selected=[(n,i) for n,i in enumerate(people) if i in active]
                if len(selected)<2:
                    out['excluded'][name]='fewer than two paired clusters'
                    continue
                x=np.asarray([[models[s][i] for s in keep] for n,i in selected])
                y=np.asarray([[results[s][n].mean() for s in keep] for n,i in selected])
                out['associations'][name]=dict(slots=keep,**relation(x,y,fold))
    for space in ('free','matched','library'):
        values={}
        for method in ('equal','random','greedy','cem','ppo','rppo'):
            for mode in (('deterministic','sampled') if method in ('ppo','rppo') else ('evaluate',)):
                items=[ready(f'f{fold}-s{seed}-{space}-{method}-{mode}') for seed in seeds]
                values[method+'-'+mode]=np.stack([policies(x,people) for x in items],1)
        out['policies'][space]={name:dict(versus_random=paired(y,values['random-evaluate'],fold),
                    versus_cem=paired(y,values['cem-evaluate'],fold)) for name,y in values.items()}
        if space=='free':
            for slot,v in results.items():out['controls'][str(slot)]=paired(v,values['cem-evaluate'],fold)
    json.dumps(out,allow_nan=False)
    return out

def run(c):
    report=compute(c.job['settings']['fold'])
    c.s.update(step=len(report['associations']),examples=len(report['associations'])*2000)
    c.finish(report)

