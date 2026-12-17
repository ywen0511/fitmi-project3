"""Produce a sanitized diagnostic only from restored V1-derived diagnostic jobs."""
from p3.v2.runtime import load
from p3.v2.grid import ROOT
import numpy as np
a=load('audit',True)
b=load('audit-decoding',True)
with (ROOT/'reports/v2/AUDIT.md').open('w') as out:
    def emit(text):print(text,file=out)
    emit('# Diagnosis of the archived V1 r1 comparison\n')
    rows=a['cancellation']
    emit(f"Across {len(rows)} validation cases, the largest paired change in a GRU plan contrast was {max(r['span'] for r in rows):.3g}. The frozen maximum was {max(r['frozen'] for r in rows):.3g}. A deliberate plan-specific effect produced a span of at least {min(r['responsive'] for r in rows):.3g}. A common additive update left the ordering unchanged at numerical precision. V1 used this additive channel during simulated feedback. No V1 fit enters V2.")
    emit(f"\n## Fixed plans\n\nPlan {a['metrics']['plan']} (zero-based) maximized mean gain on {len(a['rows'])} validation patients. Its held-out evaluation uses the same 32 plans and 16 draws as the archived comparison. The shuffled control rotates predicted rankings across patients. Regrets average seeds.\n")
    emit('| Model | Most frequent optimum | Share | Ties | Personalized regret | Universal regret | Shuffled regret |\n|---|---:|---:|---:|---:|---:|---:|')
    for m,r in a['diagnosis'].items():
        emit(f"| {m} | {np.argmax(r['winners'])} | {r['modal']:.3f} | {r['ties']} | {r['regret']:.5f} | {r['universal']:.5f} | {r['shuffled']:.5f} |")
    emit('\n## Policy behavior\n\nValidation uses the archived training simulator and matched exogenous draws. The two decoding modes use the same validation patients. Stop tokens were unavailable in the historical test export. A library action has no stop token. Modal share counts identical full weekly allocations. The task columns are aggregate percentages in v3 order.\n')
    emit('| Policy | Split and mode | Minutes | Unused | Zero share | Stop share | Unique | Modal share | Best library match | Entropy at final update | Task percentages |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
    for key,test in a['policies'].items():
        for mode,r,stop in [('test deterministic',test,None)]+[('validation '+row['mode'],row['allocation'],row['stop']) for row in b['rows'] if row['key']==key]:
            mix=np.asarray(r['tasks'])
            mix=' '.join(str(x) for x in np.round(100*mix/max(1,mix.sum()),1))
            stop='—' if stop is None else f'{stop:.4f}'
            emit(f"| {key} | {mode} | {r['minutes']:.2f} | {r['unused']:.2f} | {r['zero']:.4f} | {stop} | {r['distinct']} | {r['modal']:.4f} | {max(r['library']):.4f} | {test['entropy'][-1]:.3f} | {mix} |")
    data=a['resources']
    emit(f"\n## Accounting\n\n{len(data)} V1 r1 cells. Sum of last-attempt wall times {sum(r[2] for r in data):.1f} seconds, including CPU work. Recorded worker timers sum to {sum(r[3] for r in data):.1f} seconds. Summed CUDA context timers {sum(r[4] for r in data):.4f} hours. Maximum reported device allocation {max(r[5] or 0 for r in data)} bytes. Extra attempts {a['metrics']['retries']}. The archived counters mix simulation decisions, training examples and optimizer batches. The encrypted evidence keeps them by job. Prior failed-attempt wall time, allocation intervals and sampled device utilization are unavailable. Accelerator consumption is unverified.")
    emit('\n[Plan and resource evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-audit) and [decoding evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-audit-decoding) are encrypted.')
