"""Sanitized summaries of authenticated fold development evidence."""
import numpy as np
from p3.v2.analysis import paired
from p3.v2.rescore import check

def policy_tables():
    return (['', '## Optimization diagnostics', '',
      'The statistics average all minibatch updates. The final column flags a modal weekly allocation above 95% or deterministic validation gain no higher than random. Separate prior and credit runs retain the original comparison.', '',
      '| Fit | Prior | Credit | Parameters | Approximate KL | Entropy | Clip fraction | Value loss | Diagnostic needed |',
      '|---|---|---|---:|---:|---:|---:|---:|---|'],
      ['', '## Validation spending', '',
      'Minutes are per week. Quantiles give the 5th, 25th, 50th, 75th and 95th percentiles. The zero, stop and modal columns give fractions of weeks. The restricted library has no stop token. Task shares follow v3 score order.', '',
      '| Fit | Decode | Mean | Quantiles | Unused | Zero | Stop | Modal | Templates | Task shares (%) |',
      '|---|---|---:|---|---:|---:|---:|---:|---:|---|'])

def policy(k,s,updates,spending):
    v=s['metrics']
    stats=np.concatenate([b['stats'].numpy() for b in s['batches']])
    check(stats.shape==(v['updates'],6) and np.isfinite(stats).all(),'invalid policy update table')
    kl,h,clip,loss=stats.astype(float).mean(0)[:4]
    updates.append(f"| {k} | {v['prior']} | {v['credit']} | {v['parameters']} | {kl:.5g} | {h:.5g} | {clip:.5g} | {loss:.5g} | {v['diagnostic_needed']} |")
    for name,b in [*s['validation'].items(),('random',s['random'])]:
        a=b['actions'].numpy()
        x=a.sum((-1,-2)).ravel()
        q=b['accounting']
        check(np.array_equal(np.bincount(x.astype(int),minlength=181),q['histogram']),'spending histogram')
        quantiles=' / '.join(f'{y:.4g}' for y in np.quantile(x,[.05,.25,.5,.75,.95]))
        shares=' / '.join(f'{y:.1f}' for y in a.reshape(-1,10).sum(0)*100/x.sum()) if x.sum() else '—'
        spending.append(f"| {k} | {name} | {x.mean():.3f} | {quantiles} | {180-x.mean():.3f} | {q['zero']:.5g} | {q['stop']:.5g} | {q['modal']:.5g} | {q['templates']} | {shares} |")

def fork_table():
    return ['', '## Paired development continuations', '',
        'These simulated interventions isolate response sensitivity. They do not estimate the held-out scheduling effect. Each row follows both responses through day 182. Intervals resample patient clusters 2,000 times within fold after averaging weeks and both response levels for the control comparisons. Each fit has one training seed. A switch means the delivered minutes differed in at least one week after the intervention.', '',
        '| Fit | History | People | Probes | Switches | High minus low gain (95% interval) | Updated minus frozen | Updated minus shuffled |',
        '|---|---|---:|---:|---:|---|---|---|']

def forks(k,s,r,table):
    by={}
    for b in s['forks']:
        u,v=b['updated0'],b['updated2']
        changes=(u['minutes']!=v['minutes']).flatten(1).any(1).numpy()
        g={mode:np.stack([b[mode+i]['scores']['gain'].numpy() for i in ('0','2')]) for mode in ('updated','frozen','shuffled')}
        a=g['updated']
        diffs=np.stack([a[1]-a[0],(a-g['frozen']).mean(0),(a-g['shuffled']).mean(0),changes],axis=1)
        check(len(diffs)==len(b['people']),'unmatched intervention')
        for i,diff in zip(b['people'],diffs):
            key=(i,b['week'],b['cut'])
            check(key not in by,'duplicate fork')
            by[key]=diff
    check(len(by)==s['metrics']['probes'] and sum(row[-1] for row in by.values())==s['metrics']['behavioral_changes'],'fork totals')
    def interval(a):
        z=paired(a[:,None,None],np.zeros_like(a[:,None,None]),r['fold'])
        lo,hi=z['interval']
        return f"{z['point']:.5g} [{lo:.5g}, {hi:.5g}]"
    val={i for i,w,h in by if h==0}
    for tag,persons,cut in [('validation warm',val,5),('validation cold',val,0),('training support',{i for i,w,h in by}-val,5)]:
        x=np.array([[by[i,w,cut] for w in (2,12,22)] for i in sorted(persons)])
        check(len(x)>1 and np.isfinite(x).all(),'invalid paired forks')
        values=' | '.join(interval(col) for col in x.mean(1)[:,:3].T)
        table.append(f"| {k} | {tag} | {len(x)} | {len(x)*3} | {int(x[:,:,3].sum())} | {values} |")
