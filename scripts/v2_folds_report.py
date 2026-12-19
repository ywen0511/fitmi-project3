"""Public development statistics. No holdout data are read by this report."""
import os,json
from pathlib import Path
from p3.v2.aggregate_cache import memo,evidence as receipt,digest
from p3.v2.grid import ROOT,registered,NAMES
from p3.v2.runtime import load
from p3.v2.milestone import restored

def report():
    b=Path(os.environ['V2_ROOT'])/'records'
    rows=['# Fold development checks','','Each row is an authenticated restoration followed by numerical replay. Each fold uses its own training set and validation pool. Fold 1 is the primary replication. Neither fold is external validation. The membership of the patient groups and all individual decisions stay encrypted.',
        '', '| Fit | Family | Training steps | Selected | Elapsed seconds | Fit checks |',
        '|---|---|---:|---:|---:|---|']
    feedback=['','## Responses to one newly revealed measurement','',
        'The comparisons cover weeks 2, 12 and 22. They include warm and cold validation histories as well as within-training support probes. Each person can contribute multiple probes. Allocation change counts the actual selected week after the second CEM round. No downstream improvement is inferred from these counts.',
        '', '| Fit | Probes | Above threshold | Median span | Rank changes | Allocation changes | Repeated probes | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    policies=['','## Validation policies','',
        'Validation results are limited to training diagnostics. The primary posterior failure precludes a claim of calibrated P4C uncertainty.',
        '', '| Fit | Batches | Decisions | Optimizer steps | Selected batch | Deterministic gain | Sampled gain | Random gain | Deterministic zero-week fraction | Modal template fraction | Provisional |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    import v2_validation_tables as tables
    updates,spending=tables.policy_tables()
    paths=tables.fork_table()
    version=[digest(Path(__file__)),digest(Path(tables.__file__))]
    def summarize(k,r,v):
        paths,updates,spending,policies=[],[],[],[]
        if r['stage']=='fork':
            tables.forks(k,load(k,True),r,paths)
        else:
            s=load(k,True)
            tables.policy(k,s,updates,spending)
            a=s['validation']['deterministic']
            y=s['validation']['sampled']
            policies.append(f"| {k} | {v['rounds']} | {v['weeks']} | {v['updates']} | {v['selected']} | {a['gain'].mean():.6g} | {y['gain'].mean():.6g} | {s['random']['gain'].mean():.6g} | {a['accounting']['zero']:.4g} | {a['accounting']['modal']:.4g} | {v['provisional']} |")
        return paths,updates,spending,policies

    for k,j in registered().items():
        if j.get('access')!='development' or not (b/(k+'.replayed')).is_file():continue
        r=j['settings'];result=receipt(k)
        f=restored(k).parent
        v=json.loads((f/'metrics.json').read_text())
        p=json.loads((f/'provenance.json').read_text())
        if r['stage']=='feedback':
            q=v['feedback']
            feedback.append(f"| {k} | {q['probes']} | {q['responsive']} | {q['span'][2]:.6g} | {q['rank_changes']} | {q['action_changes']} | {result['repeated']} | {q['passed']} |")
        elif r['stage']=='fork' or ('method' in r and r['stage'] in ('fit','prior','credit')):
            summary=memo(restored(k),[version,r,v,result],lambda:summarize(k,r,v))
            for target,entries in zip((paths,updates,spending,policies),summary):
                target.extend(entries)
        elif r['stage']=='fit':
            if r.get('world')=='disjoint':
                name='P4C and primary rival'
                status='two training halves'
            else:
                name=NAMES[j['model']-1]
                if 'overfit' in result:status='small-batch check '+('passed' if result['overfit'] else 'failed')+(', provisional' if result['provisional'] else '')
                elif 'converged' in v:status='ELBO '+('passed' if v['converged'] else 'failed')+', posterior unsupported'
                else:status='validation reconstructed'
            rows.append(f"| {k} | {name} | {p['steps']} | {p.get('selected') or '—'} | {p['seconds']:.3f} | {status} |")
    if len(policies)==7:policies+=['','No policy training result has completed numerical replay in this snapshot.']
    (ROOT/'reports/v2/DEVELOPMENT.md').write_text('\n'.join(rows+feedback+paths+policies+updates+spending)+'\n')
if __name__=='__main__':report()
