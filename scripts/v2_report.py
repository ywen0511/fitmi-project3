"""Generate public aggregate-only progress from records and authenticated restorations."""
from pathlib import Path
import os,json,collections,time,datetime
from p3.v2.grid import release_key,ROOT,DIR,CFG,NAMES,RUN,registered,expand
from p3.v2.runtime import load,digest
from p3.v2.milestone import restored

OUT=ROOT/'reports/v2'
BASE=Path(os.environ['V2_ROOT'])
REC=BASE/'records'
link='https://github.com/ywen0511/fitmi-project3/releases/tag/results-'+RUN+'-'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(name,rows):(OUT/(name+'.md')).write_text('\n'.join(rows)+'\n')
def fold_fields(key):
    data=load(key,True)
    return {field:data[field] for field in ('telemetry','epoch','selected','parameters') if field in data}

def report():
    from p3.v2.aggregate_cache import unchanged,memo
    jobs=registered()
    from p3.v2.lateverify import code
    state={k:read(REC/(k+'.json')) for k in jobs}
    architecture=read(DIR/'architecture.json')
    totals=collections.Counter()
    titles=['# Acceptance register','','Execution, integrity, implementation validity and benefit are independent. A dash means an assessment has not been made. Unassigned slots stay visible until the signed selection is available.','',
    '| Cell | Execution | Integrity | Numerical replay | Scientific acceptance | Benefit |','|---|---|---|---|---|---|']
    delivery=['# Computation and recovery','','Elapsed time includes initialization. CUDA time measures process access only. Device samples are recorded separately. A dash means unavailable.','',
    '| Job and release | Wall seconds | CUDA hours | Samples | Mean GPU % | Peak CUDA MiB | Peak RSS MiB | Steps | Examples | Epochs | Selected | Parameters |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    values={}
    intervals={}
    probe=['# Restored panel feedback','','Each comparison uses 786 locked probes across weeks 2, 12 and 22, with warm, cold and observed training histories. The last column counts probes at which the selected allocation changed after both rounds. The same person contributes multiple probes. The cancellation check alone cannot establish improved outcomes.','','| Model | Responsive | Independently repeated | Median span | Maximum span | Ranking changes | Allocation changes |','|---|---:|---:|---:|---:|---:|---:|']
    from p3.v2.analysis import forecast_intervals
    from p3.v2.rescore import expand as masks
    from p3.v2.rescore import Cohort,corrected
    panel=Cohort("panel")
    for key,r in state.items():
        phase=r.get('status',jobs[key].get('status','planned'))
        totals[phase]+=1
        integrity='pending'
        replay='pending'
        science=jobs[key]['settings'].get('exclusion') or 'pending'
        model=jobs[key]['model']
        if phase!='excluded' and str(model) in architecture and not architecture[str(model)]['validated']:
            science='upstream or component evidence unresolved'
        if phase!='excluded' and model in (12,13,14,21) and key!='posterior' and not key.startswith('nuts-'):
            science='posterior unsupported for adaptive claims'
        if phase=='complete' and (REC/(key+'.verified')).exists():
            receipt=read(REC/(key+'.verified'))
            assert r['commit']==receipt['commit'] and r['hash']==unchanged(key,r['hash'])
            integrity='restored'
            totals['restored']+=1
            if jobs[key]['kind']=='fold':
                data=memo(restored(key),['fields-v1',r['hash']],lambda:fold_fields(key))
                v={}
            else:
                data=load(key,True)
                values[key]=v=data['metrics']
            if key.startswith('screen-'):
                v['table']=corrected(panel,data)
                intervals[key]=forecast_intervals(masks(panel,data['rows'],panel.val,True),2)
            p=read(restored(key).parent/'provenance.json')
            samples=data.get('telemetry',[])
            mean=round(sum(s[1] for s in samples)/len(samples),1) if samples else '-'
            peak=round(p['gpu_peak']/2**20) if p['gpu_peak'] else '-'
            delivery.append(f"| [{key}]({link+release_key(key)}) | {p['seconds']:.2f} | {p['gpu_hours']:.5f} | {len(samples)} | {mean} | {peak} | {p['ram_peak_kib']//1024} | {p['steps']} | {p['examples']} | {data.get('epoch','-')} | {data.get('selected','-')} | {data.get('parameters','-')} |")
            if key.startswith("nuts-") and (OUT/'POSTERIOR.md').exists() and 'combined diagnostic failed' in (OUT/'POSTERIOR.md').read_text():
                science='combined chains failed convergence'
            if key=="posterior" and not v["accepted"]:science="failed convergence";replay="failed, undefined tail ESS"
            proof=read(REC/(key+'.replayed'))
            if proof.get('hash')==r['hash'] and proof.get('verifier')==code(key):
                replay='replayed'
                totals['replayed']+=1
                if key=='milestone':science='development loop passed'
                if key.startswith('fixed-') and not proof['result'].get('stable'):science='unstable'
                elif key.startswith('fixed-') and not proof['result']['feedback']['passed']:science='nonresponsive on locked probes'
                if key.startswith('fixed-') and proof['result'].get('stable'):
                    f=v['feedback']
                    probe.append(f"| [{NAMES[jobs[key]['model']-1]}]({link+release_key(key)}) | {f['responsive']} | {proof['result']['repeated']} | {f['span'][2]:.6g} | {f['max_span']:.6g} | {f['rank_changes']} | {f['action_changes']} |")
        titles.append(f'| {key} | {phase} | {integrity} | {replay} | {science} | — |')
    slots=read(DIR/'expanded.json') or expand([None]*5)
    for k in (k for k in slots if k not in jobs):titles.append(f'| {k} | planned | — | — | pending | — |')
    write('ACCEPTANCE',titles)
    write('COMPUTE',delivery)
    screen=['# Development panel screening','','Only authenticated restored results appear here. The primary comparison uses conditional visit predictions with observed duration as a proxy. The native controls have their own next-task target. The eligibility column distinguishes blocked adaptive claims from forecast evidence.','',
    '| ID | Candidate | Forecast evidence | Fixed-plan sensitivity | Eligibility |','|---:|---|---|---|---|']
    scores=['','## Restored conditional scores','','| Candidate | Horizon | Patients | Rows | RMSE | MAE | CRPS | Coverage 90 | Width 90 | Coverage 95 | Width 95 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,name in enumerate(NAMES,1):
        k='screen-'+str(i)
        fixed='fixed-'+str(i)
        eligibility='forecast only' if i==1 else 'pending'
        if str(i) in architecture and not architecture[str(i)]['validated']:eligibility=architecture[str(i)]['reason']
        if i in (12,13,14):eligibility='Posterior convergence failed. Control only.'
        if 'selection' in values and (REC/'selection.replayed').exists():
            row=values['selection']['rows'][i-1]
            eligibility=', '.join(row['reasons']) or ('retained' if i in CFG['anchors']+values['selection']['winners'] else 'eligible, outside promotion cutoff')
        phase='restored' if k in values else state[k].get('status','planned')
        if i==18 and fixed not in values and any(state['panelpart-'+str(j)].get('status')=='running' for j in range(7)):
            state[fixed]={'status':'running in partitions'}
        screen.append(f"| {i:02} | {name} | {phase} | {state.get(fixed,{}).get('status','—' if i==1 else 'planned')} | {eligibility} |")
        for h,t in values.get(k,{}).get('table',{}).items():
            nums=' | '.join(format(t[x],'.5g') for x in ['rmse','mae','crps','coverage90','width90','coverage95','width95'])
            scores.append(f"| {name} | {h} | {t['patients']} | {t['n']} | {nums} |")
    scores+=['','## Patient-cluster uncertainty','','These 95% percentile intervals use 2,000 resamples of people within each panel mask. A patient contributes equal weight regardless of the number of task rows.','','| Candidate | Horizon | RMSE | MAE | Coverage 90 | Coverage 95 |','|---|---|---|---|---|---|']
    for key,table in intervals.items():
        name=NAMES[jobs[key]['model']-1]
        for h,a in table.items():
            line=' | '.join(f'{lo:.4g} to {hi:.4g}' for lo,hi in a.values())
            scores.append(f'| {name} | {h} | {line} |')
    write('SCREENING',screen+scores)
    write('FEEDBACK',probe)
    status=(OUT/'STATUS.md').read_text().split('## Snapshot')[0].rstrip()
    date=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    future="All 1,514 downstream slots remain pending."
    if (DIR/'expanded.json').exists():
        future=f"{len(slots):,} downstream slots are assigned by the [selection report](SELECTION.md). The register records {totals['excluded']} exclusions."
        status=status.replace('Scheduling still requires panel selection and the fold locks.','Panel selection has been committed. Test outcomes require the bilateral lock.')
    if (DIR/"paired.lock").is_file():
        status=status.replace("Neither fold has been released.","Both folds have locked selections.").replace("Test outcomes require the bilateral lock.","The bilateral lock is committed.")
    write('STATUS',[status,'','## Snapshot on '+date,'',f"Of {len(jobs)} jobs including supplemental diagnostics, {totals['complete']} finished, {totals['restored']} passed encrypted restoration, {totals['replayed']} passed numerical replay, {totals['running']} running, {totals['paused']} paused and {totals['planned']} planned. {totals['failed']} currently have failed execution status. {future} See [fold development](DEVELOPMENT.md), [Qwen recovery](RECOVERY.md), [acceptance](ACCEPTANCE.md), [screening](SCREENING.md), [release and compute accounting](COMPUTE.md) and the [ledger](RUN_LEDGER.md)."])
    print(totals)

def gate():
    import numpy as np
    from p3.v2.selection import receipt
    result=receipt('milestone')
    s=load('milestone',True)
    commit=read(REC/'milestone.json')['commit']
    summary=['# Development feedback gate','',
        f"Production revision [{commit[:12]}](https://github.com/ywen0511/fitmi-project3/commit/{commit}). [Encrypted trajectories and intervention traces]({link}milestone).",
        '',f"Fresh-process replay matched {result['trajectories']} of 6 paths, {result['decisions']} of 144 weekly choices and both rounds of plan values through washout and the day-182 assessment. Each twin used the same three development cases. The independent LSTM environment trained on a disjoint half of the development pool.",
        '', '| Role | Probes | Responsive | Rank changes | Allocation changes | Median contrast span | Maximum span | Maximum repeat difference | Failed checks |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    hashes=[]
    for m,role in [(5,'GRU'),(14,'P4C'),(4,'Environment LSTM')]:
        key='development-'+str(m)
        v=s['metrics'][key]
        proof=digest(restored(key))
        assert v['checkpoint']==proof and v['passed']
        rows=[r for b in s[key]['blocks'] for r in b['rows']]
        assert len(rows)==v['probes']==384
        difference=max(np.max(np.abs(np.subtract(r[name],r['replay_'+name]))) for r in rows for name in ('high','low'))
        summary.append(f"| {role} | {len(rows)} | {v['responsive']} | {v['rank_changes']} | {v['action_changes']} | {v['span'][2]:.7g} | {v['max_span']:.7g} | {difference:.7g} | 0 |")
        hashes.append(f"- [{role}]({link+release_key(key)}) `{proof}`")
    f=s['metrics']['fixtures']
    summary+=['',f"The positive fixture reversed the preferred task with span {f['positive']['span']:.7g}. The null and the deliberately restored V1 common offset both left the allocation unchanged, with spans {f['null']['span']:.7g} and {f['shortcut']['span']:.7g}. The checker rejected the common offset. All three fixture outcomes matched their specification.",
        '', 'Each probe varies one revealed response at weeks 2, 12 or 22. The span measures the largest change in a pairwise comparison among 64 first-round candidates. Zero checks failed on replay, withheld updates or private-input perturbations. Rank changes include small numerical differences. Responsiveness requires a span exceeding ten times the locked tolerance. Multiple probes come from each person.',
        '', 'This passes the development loop requirement only. The primary posterior diagnostic failed convergence. These tests establish neither improved retained gain nor clinical efficacy.',
        '', '## Restored fit SHA-256 values','',*hashes,'','## Reproduction','','```bash','"$UCB_PYTHON" scripts/v2.py verify milestone','"$UCB_PYTHON" scripts/v2_report.py','```']
    write('GATE',summary)

if __name__=='__main__':
    report()
    if (REC/'milestone.replayed').exists():gate()
