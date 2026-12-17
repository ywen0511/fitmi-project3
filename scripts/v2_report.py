"""Generate public aggregate-only progress from records and authenticated restorations."""
from pathlib import Path
import os,json,collections,time,datetime
from p3.v2.grid import ROOT,DIR,CFG,NAMES,RUN,registered,expand
from p3.v2.runtime import load,digest
from p3.v2.milestone import restored

OUT=ROOT/'reports/v2'
BASE=Path(os.environ['V2_ROOT'])
REC=BASE/'records'
link='https://github.com/ywen0511/fitmi-project3/releases/tag/results-'+RUN+'-'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def write(name,rows):(OUT/(name+'.md')).write_text('\n'.join(rows)+'\n')
def report():
    jobs=registered()
    state={k:read(REC/(k+'.json')) for k in jobs}
    totals=collections.Counter()
    titles=['# Acceptance register','','Execution, integrity, implementation validity and benefit are independent. A dash means an assessment has not been made. Unassigned slots stay visible until the signed selection is available.','',
    '| Cell | Execution | Integrity | Numerical replay | Scientific acceptance | Benefit |','|---|---|---|---|---|---|']
    delivery=['# Computation and recovery','','Elapsed time includes initialization. CUDA time measures process access only. Device samples are recorded separately. A dash means unavailable.','',
    '| Job and release | Wall seconds | CUDA hours | Samples | Mean GPU % | Peak CUDA MiB | Peak RSS MiB | Steps | Examples | Epochs | Selected | Parameters |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    values={}
    intervals={}
    probe=['# Restored panel feedback','','Each comparison uses 786 locked probes across weeks 2, 12 and 22, with warm, cold and observed training histories. The last column counts probes at which the executed allocation changed after both rounds. The same person contributes multiple probes. The cancellation check alone cannot establish improved outcomes.','','| Model | Responsive | Independently repeated | Median span | Maximum span | Ranking changes | Allocation changes |','|---|---:|---:|---:|---:|---:|---:|']
    from p3.v2.analysis import forecast_intervals
    from p3.v2.rescore import expand as masks
    from p3.v2.rescore import Cohort,corrected
    panel=Cohort("panel")
    for key,r in state.items():
        phase=r.get('status','planned')
        totals[phase]+=1
        integrity='pending'
        replay='pending'
        science='pending'
        if (REC/(key+'.verified')).exists():
            receipt=read(REC/(key+'.verified'))
            assert r['commit']==receipt['commit'] and r['hash']==digest(restored(key))
            integrity='restored'
            totals['restored']+=1
            data=load(key,True)
            values[key]=v=data['metrics']
            if key.startswith('screen-'):
                v['table']=corrected(panel,data)
                intervals[key]=forecast_intervals(masks(panel,data['rows'],panel.val,True),2)
            p=read(restored(key).parent/'provenance.json')
            samples=data.get('telemetry',[])
            mean=round(sum(s[1] for s in samples)/len(samples),1) if samples else '-'
            peak=round(p['gpu_peak']/2**20) if p['gpu_peak'] else '-'
            delivery.append(f"| [{key}]({link+key}) | {p['seconds']:.2f} | {p['gpu_hours']:.5f} | {len(samples)} | {mean} | {peak} | {p['ram_peak_kib']//1024} | {p['steps']} | {p['examples']} | {data.get('epoch','-')} | {data.get('selected','-')} | {data.get('parameters','-')} |")
            if key=="posterior" and not v["accepted"]:science="failed convergence";replay="failed, undefined tail ESS"
            proof=read(REC/(key+'.replayed'))
            if proof.get('hash')==r['hash'] and proof.get('verifier')==digest(ROOT/'p3/v2/verify.py'):
                replay='replayed'
                if key.startswith('fixed-') and proof['result'].get('stable'):
                    f=v['feedback']
                    probe.append(f"| [{NAMES[jobs[key]['model']-1]}]({link+key}) | {f['responsive']} | {proof['result']['repeated']} | {f['span'][2]:.6g} | {f['max_span']:.6g} | {f['rank_changes']} | {f['action_changes']} |")
        titles.append(f'| {key} | {phase} | {integrity} | {replay} | {science} | — |')
    slots=read(DIR/'expanded.json') or expand([None]*5)
    for k in slots:titles.append(f'| {k} | planned | — | — | pending | — |')
    write('ACCEPTANCE',titles)
    write('COMPUTE',delivery)
    screen=['# Development panel screening','','Only authenticated restored results appear here. The primary comparison uses conditional visit predictions with observed duration as a proxy. The native controls have their own next-task target. No family has passed the full promotion procedure yet.','',
    '| ID | Candidate | Forecast evidence | Fixed-plan sensitivity | Eligibility |','|---:|---|---|---|---|']
    scores=['','## Restored conditional scores','','| Candidate | Horizon | Patients | Rows | RMSE | MAE | CRPS | Coverage 90 | Width 90 | Coverage 95 | Width 95 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,name in enumerate(NAMES,1):
        k='screen-'+str(i)
        fixed='fixed-'+str(i)
        eligibility='forecast only' if i==1 else 'pending'
        phase='restored' if k in values else state[k].get('status','planned')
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
    write('STATUS',[status,'','## Snapshot on '+date,'',f"Of {len(jobs)} jobs including supplemental diagnostics, {totals['complete']} finished, {totals['restored']} passed encrypted restoration, {totals['running']} are running and {totals['paused']} are paused and {totals['planned']} are planned. {totals['failed']} currently have failed execution status. All {len(slots)} downstream slots remain pending. See [acceptance](ACCEPTANCE.md), [screening](SCREENING.md), [release and compute accounting](COMPUTE.md) and the [ledger](RUN_LEDGER.md)."])
    print(totals)
if __name__=='__main__':report()
