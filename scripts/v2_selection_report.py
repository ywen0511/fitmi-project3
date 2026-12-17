"""Publish only restored model-level evidence. Preserve eligibility and unsupported cells."""
from p3.v2.grid import CFG,NAMES,ROOT,DIR,sha
from p3.v2.selection import receipt
from p3.v2.folds import specification
from p3.v2.runtime import load
from p3.v2.analysis import paired
import json,numpy as np

def render():
    receipt('selection')
    s=load('selection',True)
    grid=json.loads((DIR/'expanded.json').read_text())
    assert grid==specification()
    selected=s['metrics']['winners']
    env=s['metrics']['worlds']
    names=lambda ids:', '.join('empty' if i is None else NAMES[i-1] for i in ids)
    out=['# Panel selection','',f"The five competitive slots in protocol order are {names(selected)}. The fixed comparisons are {names(CFG['anchors'])}. Unsupported anchors retain their control role only.",
        '',f"Primary environment family {names(env[:1])}. Alternate family {names(env[1:2])}. Both require independent training and validation in each fold.",
        '',f"The [committed expansion](../../plans/v2/expanded.json) contains {len(grid):,} rows with canonical digest `{sha(grid)}`. All choices below use development evidence.",
        '', '## Candidate scores','',
        'Short and long errors average patient-balanced RMSE across visit and calendar horizons, respectively. Calibration is the mean absolute 90% coverage error. Response error averages absolute contrast errors on all 1,128 unordered plan pairs relative to the prespecified heterogeneous fixture. Lower is better on each axis. Percentiles use eligible within-group midranks. Cost is elapsed refit time in seconds.',
        '', '| ID | Candidate | Short | Long | Calibration | Response | Pareto | Four percentiles | Worst | CRPS | Cost | Disposition |',
        '|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|']
    rivals=['','## Environment ranking','',
        'Each component contributes one fifth of the mean percentile rank among eligible families. A smaller value is better. The 30-day RMSE and then refit seconds break ties. The spread column measures discrepancy in within-person predictive dispersion. The last bias averages absolute errors stratified by dose and elapsed gap.',
        '', '| Candidate | Visit RMSE | Calendar RMSE | Calibration | Spread | Dose and gap bias | Mean percentile | 30-day RMSE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    fixed=['','## Fixed-plan sensitivity','',
        'Each of 51 patients contributes equally to mean regret. A separate development LSTM provides the simulated reference. A universal schedule was selected on 64 different development patients. Positive paired differences indicate lower regret from the personalized recommendation. Intervals use 2,000 patient bootstrap samples. No outcome represents a clinical effect.',
        '', '| Model | Modal share | Tied optima | Regret | Universal regret | Shuffled regret | Benefit over universal (95% interval) | Benefit over shuffled (95% interval) |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    q=np.stack([v['scores'].numpy().mean(0) for v in load('fixed-4',True)['world'][64:]])
    idx=np.arange(len(q))
    fmt=lambda v:'—' if v is None else format(v,'.6g')
    for i,name in enumerate(NAMES,1):
        r=s['panel'][i]
        disposition=', '.join(r['reasons']) or ('anchor' if i in CFG['anchors'] else 'selected' if i in selected else 'dominated' if not r['pareto'] else 'lost ranking or tie break')
        out.append('| '+' | '.join([str(i),name,*map(fmt,r.get('axes',[None]*4)),str(r.get('pareto','—')),', '.join(map(fmt,r.get('percentile',[]))) or '—',fmt(r.get('worst')),fmt(r.get('crps')),fmt(r['seconds']),disposition])+' |')
        if i in CFG['generator']:
            rivals.append('| '+' | '.join([name,*map(fmt,r['generator']),fmt(r.get('generator_rank')),fmt(r['table']['30']['rmse'])])+' |')
        if i==1:continue
        f=r['sensitivity']
        p=load('fixed-'+str(i),True)
        if not p['metrics']['stable']:continue
        chosen=np.array([v['scores'].numpy().mean(0).argmax() for v in p['plans']])
        shuffled=np.roll(chosen,np.random.default_rng(9101).integers(1,len(q)))
        def benefit(other):
            x=paired(q[idx,chosen,None,None],q[idx,other,None,None],2)
            return fmt(x['point'])+' ('+' to '.join(map(fmt,x['interval']))+')'
        fixed.append('| '+' | '.join([name,fmt(f['modal']),str(f['ties']),fmt(f['personalized']),fmt(f['universal_plan']),fmt(f['shuffled']),benefit(f['universal']),benefit(shuffled)])+' |')
    (ROOT/'reports/v2/SELECTION.md').write_text('\n'.join(out+rivals+fixed)+'\n')

if __name__=='__main__':render()
