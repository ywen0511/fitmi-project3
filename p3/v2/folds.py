"""Expand the locked slots after verified selection, and guard all holdout transitions."""
from .grid import stage_name,DIR,CFG,NEURAL,RUN,expand,sha
from .rescore import check
from .data import Cohort
from .runtime import load,digest
from pathlib import Path
import json,numpy as np,torch,os

def bind(choices,worlds,eligible,settings):
    grid=expand(choices)
    check(len(worlds)>=2 and all(m in CFG['generator'] for m in worlds),'two supported generators required')
    for key,spec in grid.items():
        m=spec.get('model')
        reason=''
        if 'slot' in spec:
            if m is None:reason='no eligible member of family '+str(spec['slot']-4)
            elif spec['stage']=='disjoint' and m not in (14,worlds[0]):reason='disjoint sensitivity restricted to P4C and strongest supported rival'
            elif not eligible[m] and spec['stage'] in ('updated','alternate','fork','shuffled'):
                reason='unsupported adaptive anchor, retain controls only'
        if 'world' in spec:
            m=worlds[1] if spec['world']=='alternate' else worlds[0]
        spec.update(model=m,exclusion=reason,configuration=settings.get(m),primary=worlds[0],alternate=worlds[1])
    return grid

def specification():
    s=load('selection',True)
    rows=s['panel']
    picked={i:load('refit-'+str(i),True)['model'].get('setting') for i in rows}
    decisions=s['metrics']
    check(decisions['expanded']==sha(expand(decisions['winners'])),'stale screen expansion')
    return bind(decisions['winners'],decisions['worlds'],{i:r['eligible'] for i,r in rows.items()},picked)

def jobs_for(grid,base):
    out={}
    for key,r in grid.items():
        fold=r['fold'];stage=r['stage'];seed=r.get('seed',3101)
        prefix=f'f{fold}-s{seed}'
        method=r.get('method')
        m=r['model']
        fit=stage=='fit' and not method
        train=method in ('ppo','rppo') and stage in ('fit','prior','credit','parity')
        diagnostic=stage in ('feedback','fork')
        access='development' if fit or train or diagnostic else 'holdout'
        deps=['selection']
        if not fit:
            deps.append(f'f{fold}-world-primary')
            if stage=='alternate':deps.append(f'f{fold}-world-alternate')
            if stage=='disjoint':deps.append(f'f{fold}-world-disjoint')
            if 'slot' in r:deps.append(prefix+'-t'+str(r['slot'])+'-fit')
            if method:
                deps.append(prefix+'-t0-fit')
                if method in ('ppo','rppo') and stage!='fit':deps.append(key.rsplit('-',1)[0]+'-fit')
        if seed in CFG['seeds'][1:] and stage=='fit' and 'world' not in r:
            deps.append(key.replace('-s'+str(seed)+'-','-s1701-'))
        if stage=='analysis':
            deps=[k for k,v in grid.items() if v['fold']==fold and v['stage']!='analysis' and not v['exclusion']]
        gpu=(m in NEURAL) if fit or diagnostic else (stage!='analysis')
        if stage=='fork':
            gpu=True
            deps.append(key.removesuffix('fork')+'feedback')
        if diagnostic and r.get('slot')==0:
            gpu=True
            deps.append(f'f{fold}-world-alternate')
        out[key]=dict(base,id=key,stage=stage_name(key),kind='fold',seed=seed,model=m or 0,
                       dependencies=deps,settings=r,gpu=gpu,access=access,config=sha([base['config'],r]),
                       status='excluded' if r['exclusion'] else 'planned')
    check(all(set(v['dependencies'])<=set(grid)|{'selection'} for v in out.values()),'unregistered prerequisite')
    return out

def authorize(job):
    """Read only paired lock digests. Neither trainer browses the other fold's scores."""
    if job['model']==9 and ((job['id'].startswith(('f1-s1702-','f1-s1701-')) or '-s1703-' in job['id']) and job['settings']['stage'] in ('feedback','fork') or job['access']=='holdout'):
        # Configure upstream Mamba before the first lazy import, for both execution and replay.
        os.environ.update(MAMBA_DETERMINISTIC='1',TRITON_CACHE_AUTOTUNING='0')
        for suffix in ('M','N','K','DSTATE'):
            os.environ.pop('TRITON_AUTOTUNE_BLOCK_SIZE_'+suffix,None)
    specs=json.loads((DIR/'expanded.json').read_text())
    check(specs[job['id']]==job['settings'] and not job['settings']['exclusion'],'unassigned slot')
    from .selection import receipt
    receipt('milestone')
    if job['access']=='holdout':
        lock=json.loads((DIR/'paired.lock').read_text())
        import subprocess
        check(json.loads(subprocess.check_output(['git','show','HEAD:plans/v2/paired.lock']))==lock,'uncommitted test barrier')
        check(lock['manifest']==sha(specs) and set(lock['folds'])=={'0','1'},'dual lock')
        from .milestone import restored
        jobs=jobs_for(specs,dict(config=''))
        for f in ('1','0'):
            expected={k for k,v in jobs.items() if v['access']=='development' and v['settings']['fold']==int(f) and not v['settings']['exclusion']}
            check(set(lock['folds'][f])==expected,'missing locked decisions')
            for k in expected:
                check(digest(restored(k))==lock['folds'][f][k],'changed model or policy')
                receipt(k)

def cohort(role,fold,holdout=False):
    d=Cohort(role,fold)
    if not holdout:
        allowed=set(d.train)|set(d.val)
        d.rows={i:a for i,a in d.rows.items() if i in allowed}
        d.f=d.f[d.f.person.isin(allowed)].copy()
        check(not set(d.rows)&set(d.test),'unexpected holdout access')
        del d.test,d.cases
    return d

def train(c,d,m,setting):
    if m in NEURAL:
        from .neural import train as optimize
        if m in (17,18):
            from .foldbank import prepare
            prepare(c,d,m)
        return optimize(c,d,setting)
    if m in (12,13,14):
        from .posterior import train as optimize
        return optimize(c,d,0)
    if m in (2,3,11):
        from .statistical import fit,evaluate
        model,coverage=fit(d,m,setting,seed=c.seed)
        rows,metrics=evaluate(model,d,d.val)
        c.s.update(model=model,coverage=coverage,rows=rows,examples=coverage['eligible'],step={2:25,3:setting,11:1}[m])
        c.finish(dict(metrics,coverage=coverage,seconds=c.elapsed()))
        return
    raise ValueError('unsupported fold fit')

def run(c):
    j=c.job;spec=j['settings']
    authorize(j)
    if spec['stage']=='fit' and 'method' not in spec:
        if spec.get('world')=='disjoint':
            from .disjoint import run as halves
            return halves(c)
        d=cohort('environment' if 'world' in spec else 'study',spec['fold'])
        return train(c,d,j['model'],spec['configuration'])
    if spec['stage']=='feedback':
        from .foldgate import run as validate
        return validate(c)
    if 'method' in spec:
        from .algorithms import run as policy
        return policy(c)
    from .evaluate import run as evaluate
    return evaluate(c)
