"""Privacy-filtered reconciliation from compute records and independent receipts."""
from pathlib import Path
from collections import Counter
import os,json,datetime
from p3.v1.grid import DIR,ROOT,CFG
base=Path(os.environ['UCB_PROJ_ENV']).parent
jobs=json.loads((DIR/'cells.json').read_text())
totals=Counter()
counts={}
urls=[]
gpu=0.
for key,j in jobs.items():
    row=base/'records-r1'/(key+'.json')
    details=json.loads(row.read_text()) if row.exists() else {}
    state=details.get('status','planned')
    c=counts.setdefault(j['kind'],Counter())
    c[state]+=1
    c['expected']+=1
    if (base/"records-r1"/(key+".replayed")).exists():c["replayed"]+=1
    if state=='complete':
        src=base/'revisions'/details['commit']/'runs'/j['stage']
        gpu+=json.loads((src/'export/jobs/0/provenance.json').read_text())['gpu_hours']
        receipt=base/'records-r1'/(key+'.verified')
        if receipt.exists() and json.loads(receipt.read_text())['commit']==details['commit']:
            c['verified']+=1
            url='https://github.com/ywen0511/fitmi-project3/releases/tag/'
            recovery=json.loads((src/'last-recovery.json').read_text())['tag']
            urls.append(f"- [{key}]({url}results-{j['stage']}) and [recovery]({url}{recovery})")
for v in counts.values():totals.update(v)
now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
dest=ROOT/'reports/v1/STATUS.md'
with dest.open('w') as f:
    print('# V1 progress at',now,file=f)
    print(f"\n{totals['complete']} of {len(jobs)} cells finished computation. {totals['verified']} have downloaded, decrypted and reloaded result packages. {totals['complete']-totals['verified']} finished cells await delivery verification. Recorded GPU time for completed cells totals {gpu:.3f} hours.",file=f)
    print('\n| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified | Rechecked |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',file=f)
    for kind,c in [*counts.items(),('Total',totals)]:
        print('|',kind,'|',' | '.join(str(c[k]) for k in 'expected planned running paused failed blocked complete verified replayed'.split()),'|',file=f)
    if totals['replayed']==len(jobs) and totals['verified']==len(jobs):
        print('\nAll corrected cells passed source and artifact checks, authenticated decryption, checkpoint reload and recovery verification. Independent replay covered the paired forecasts and the first paired patient at replicate zero for each primary scheduling comparison. The analysis was recomputed from restored data. See [operating instructions](RUNBOOK.md), [limitations](METHODS.md) and [aggregate results](RESULTS.md).\n\n## Restored encrypted releases\n',file=f)
    else:print('\nVerification here includes source identity, checksums, decryption, checkpoint reload and recovery round trip. Scientific replay and final acceptance are assessed separately. The study remains open until all mandatory checks pass. See [operating instructions](RUNBOOK.md) and [aggregate results](RESULTS.md).\n\n## Restored encrypted releases\n',file=f)
    print(*urls,sep='\n',file=f)
