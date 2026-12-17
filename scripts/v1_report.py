"""Render only aggregated comparisons. Require a completed analysis."""
from collections import defaultdict
from pathlib import Path
import os,sys
import numpy as np
from p3.v1.grid import CFG,ROOT
from p3.v1.runtime import load
from p3.v1.analysis import direction
from p3.v1.data import Cohort

out=ROOT/'reports/v1'
def line(x=''):print(x,file=dest)
def tab(cols):
    line()
    line('| '+' | '.join(cols)+' |')
    line('|'+'---|'*len(cols))
def row(*values):line('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in values)+' |')
def ci(pair):return f'[{pair[0]:.4f}, {pair[1]:.4f}]'
def label(r):
    d=direction(r['ci'])
    return dict(positive='above',negative='below',uncertain='includes zero')[d]
def chart(summary):
    items=[(k,summary[k]['main']) for k in CFG['twins']]
    bound=max(max(abs(v) for v in x['ci']) for k,x in items) or 1
    def axis(a):return 455+270*a/bound
    with (out/'paired.svg').open('w') as f:
        print('<svg xmlns="http://www.w3.org/2000/svg" width="820" height="440" viewBox="0 0 820 440"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#183346"><text x="18" y="30" font-size="19">Simulated gain differences from P4C-CEM · 95% intervals</text><path d="M455 45V398" stroke="#81909a" stroke-dasharray="5 3"/>',file=f)
        for j,(name,item) in enumerate(items):
            y=68+38*j
            a,b=item['ci']
            print(f'<text x="18" y="{y+5}">{name}</text><line x1="{axis(a)}" x2="{axis(b)}" y1="{y}" y2="{y}" stroke="#396d95" stroke-width="3"/><circle cx="{axis(item["mean"])}" cy="{y}" r="5" fill="#a14421"/>',file=f)
        for u in [-bound,0,bound]:print(f'<text text-anchor="middle" x="{axis(u)}" y="426">{u:.3f}</text>',file=f)
        print('</g></svg>',file=f)


if __name__=='__main__':
    key=sys.argv[1]
    assert key in ('first-seed','analysis')
    restored='--restored' in sys.argv
    def read(k):return load(k,restored)
    data=read(key)['report']
    seeds=CFG['training'] if key=='analysis' else [1701]
    summary=data['summary']
    panel=(out/'RESULTS.md').read_text().split('\n## Scheduling evidence')[0].rstrip()
    people=set(Cohort().cases)
    with (out/'RESULTS.md').open('w') as dest:
        line(panel)
        line("\n## Scheduling evidence\n")
        comparisons=[data["ranks"][f"forecast{h}-eligible-all"] for h in [1,5,14,30]]
        if all(direction(x["ci"])=="uncertain" for x in comparisons):
            line("Across nine twins, the matched comparisons do not establish that better forecasting leads to greater retained simulated gain. All four patient-bootstrap intervals for forecast and gain rank agreement include zero.")
        w=data["winner"]
        diff=summary[w]["main"]
        line(f"\nThe largest average CEM gain was {summary[w]['gain']['mean']:.4f} for {w}. Its difference from P4C was {diff['mean']:+.4f} with a 95% patient-bootstrap interval of {ci(diff['ci'])}. This interval conditions on the fitted seeds. It does not cover model-selection uncertainty.")
        policy=max((k for k in summary if k.startswith('policy-') and k!='policy-random'),key=lambda k:summary[k]['gain']['mean'])
        if summary[policy]['gain']['mean']>summary['p4c']['gain']['mean']:
            line(f"\nWith P4C held fixed, {policy} had the largest mean in the primary scheduler comparison at {summary[policy]['gain']['mean']:.4f}. Interpret restricted-library policies separately.")
        line("\nSee [methods and limitations](METHODS.md) and [delivery status](STATUS.md).\n")

        line(f"Run {CFG['run']} covers fold zero and {len(seeds)} training seeds. The independent evaluator reports the change from baseline to day 182 in the unclipped expected ArmCAM-scale index. Each patient contributes eight paired simulation replicates. Each interval resamples the 30 patients as clusters 2,000 times after averaging replicates and available training seeds. The largest mean among the nine primary scheduling comparisons belongs to {data['winner']}. Selection by sample mean does not establish superiority.")
        line('\n![Paired simulated gain intervals](paired.svg)')
        chart(summary)
        tab(['Method','Gain','Difference from P4C-CEM','95% interval','Interval vs zero','Seed SD','S1 difference','S2 difference'])
        for name,x in summary.items():
            m=x['main']
            row(name,x['gain']['mean'],m['mean'],ci(m['ci']),label(m),x.get('seed_sd') if x.get('seed_sd') is not None else '—',x['S1']['mean'],x['S2']['mean'])
        line('\nA value of zero inside the interval leaves the direction uncertain. The eight-plan library is a separate constrained comparison. The disjoint training check compares the validation-selected neural rival with P4C on a separate generator fit. Its paired difference is %.4f with interval %s.'%(data['disjoint']['mean'],ci(data['disjoint']['ci'])))
        line('\n## Conditional forecast performance\n')
        line('The groups contain 30 paired A participants and 200 total test participants. The horizon mask determines which participants contribute. Values average seed-specific patient-balanced estimates. Predictive scores use a Gaussian approximation. Unknown schedules are unsupported by the conditional twins. Native controls are evaluated separately on the next eligible within-task target.')
        tab(['Group','Model','Horizon','Eligible','Excluded','Targets','RMSE','MAE','CRPS','90% coverage','90% width','95% coverage','95% width'])
        for m in CFG['twins']:
            forecasts=[read(f'forecast-{m}-{s}')['metrics'] for s in seeds]
            for group,n in [('paired',30),('conditional',200)]:
                for h in ['1','5','14','30']:
                    records=[z[group][h] for z in forecasts]
                    r=records[0]
                    row(group,m,h,r['patients'],n-r['patients'],r['n'],*[float(np.mean([a[k] for a in records])) for k in ['rmse','mae','crps','coverage90','width90','coverage95','width95']])
        tab(['Native control','Targets','RMSE','MAE','CRPS'])
        for m in ('chronos','qwen'):
            r=read('native-'+m)['metrics']['native_next_task']['1']
            row(m,r['n'],r['rmse'],r['mae'],r['crps'])
        for block,cols in [('explain',['mae','agreement','recovery']),('intervene',['mae','rank','top','regret']),('learn',[]),('diverse',['crps','coverage90','width90','coverage95','width95','parameter','process','measurement','lag','endpoint_sd'])]:
            line('\n## '+dict(explain='Explainability',intervene='Intervenability',learn='Learnability',diverse='Diversability')[block]+'\n')
            if block=='learn':tab(['Model','Axis','Prefix','Eligible','Condition','Forecast RMSE','Regret','Update seconds','Belief change'])
            else:tab(['Model',*cols])
            for m in CFG['twins']:
                rows=[r for s in seeds for r in read(f'{block}-{m}-{s}')['rows']]
                if block!='learn':
                    row(m,*[float(np.mean([r[k] for r in rows])) for k in cols])
                    continue
                for axis,k in sorted(set((r['axis'],r['k']) for r in rows)):
                    for mode in ('frozen','updated'):
                        sub=[r[mode] for r in rows if r['axis']==axis and r['k']==k and r['available']]
                        row(m,axis,k,len(sub)//len(seeds),mode,float(np.sqrt(np.mean([r['score']['1']['rmse']**2 for r in sub]))),*[float(np.mean([r[j] for r in sub])) for j in ('regret','cost','change')])
        line('\n## Agreement with simulated retained gain\n')
        line('Spearman correlations use descending quality and gain with midranks. Forecast and explanation errors, intervention regret and diversity CRPS are negated. Learning uses the reduction in regret from updating. Each bootstrap reranks both quantities on the same sampled patients. Common masks intersect all forecast horizons. Excluded rows omit the evaluator family. A reversal lists a method ranked higher on quality followed by one ranked higher on gain. These small-model comparisons are exploratory.')
        tab(['Comparison','Patients','Spearman','95% interval','Example reversal'])
        for name,r in data['ranks'].items():
            row(name,r['n'],r['rho'] if r['rho'] is not None else 'undefined',ci(r['ci']) if r['valid'] else 'undefined',' / '.join(r['reversals'][0]) if r['reversals'] else '—')
        line('\n## Policy budgets\n')
        tab(['Action space','Model','Seed','Decisions','Validations','Best validation gain','Equal','Random','Violations'])
        for p in ['library','policy']:
            for m in ['ppo','rppo']:
                for s in seeds:
                    z=read(f'train-{p}-{m}-{s}')['metrics']
                    row(p,m,s,z['decisions'],z['validations'],z['best'],z['baseline']['equal'],z['baseline']['random'],z['violations'])
        line('\nThe encrypted checkpoints contain training curves and joint policy diagnostics. The two policy classes use the same action masks. Simulation assumes the fitted generator and a hypothetical baseline at 52 weeks. Structural similarity can favor the generator family. Results describe simulations and cannot establish clinical effects. Observation-count prefixes omit the unrevealed remainder of an interrupted visit before scoring the next complete visit.')
