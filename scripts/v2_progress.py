"""Report only round-trip-verified recovery generations, never local patient rows."""
from pathlib import Path
import datetime,json,os,torch
from p3.recovery import Recovery,digest,verify
from p3.v2.grid import ROOT,registered
from p3.v2.rescore import check

def report():
    jobs=registered()
    b=Path(os.environ['V2_ROOT'])
    rows=['# Qwen panel recovery','',
          'Each completed patient batch contains 48 plans with 16 simulations each. This table covers only the most recent recovery generations that passed GitHub download, decryption and file verification. The live jobs may be farther along. These counts describe execution only.','',
          '| Partition | Verified UTC | Completed batches | Completed paths | Saved copies | Retired copies | Attempt |',
          '|---|---|---:|---:|---:|---:|---:|']
    total=0
    for n in range(7):
        k='panelpart-'+str(n)
        r=json.loads((b/'records'/(k+'.json')).read_text())
        source=b/'revisions'/r['commit']/'runs'
        job=jobs[k]
        proof=json.loads((source/job['stage']/'last-recovery.json').read_text())
        check(proof['round_trip_verified'],'missing recovery check')
        rec=Recovery(job,store=source/'recovery-store',commit=r['commit'])
        name,sha=proof['generations'][rec.key]
        generation=rec.path/name
        check(digest(generation/'snapshot.json')==sha,'wrong checkpoint')
        verify(generation,rec.key,r['commit'])
        obj=torch.load(generation/'state.pt',weights_only=True,map_location='cpu')
        check(obj['signature']==[r['commit'],rec.key,job['inputs'],job['config']],'wrong lineage')
        payload=obj['payload']
        count=len(payload['plans'])
        check(count==payload.get('step',0),'checkpoint count')
        total+=count
        stamp=datetime.datetime.fromtimestamp(proof['verified_unix'],datetime.timezone.utc).strftime('%Y-%m-%d %H:%M')
        rows.append(f"| [{n}](https://github.com/ywen0511/fitmi-project3/releases/tag/{proof['tag']}) | {stamp} | {count} | {count*768} | {len(proof['retained'][rec.key])} | {proof['retired']} | {r['attempt']} |")
    rows+=['',f'Across seven partitions these releases cover {total} of 51 complete patient batches and {total*768:,} of 39,168 paths. Partial days are excluded. The complete comparison additionally requires the ordered panel union, all locked probes and independent numerical replay.']
    (ROOT/'reports/v2/RECOVERY.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':report()
