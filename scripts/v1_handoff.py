"""Reconcile every immutable r1 result, including the final analysis itself."""
import os,json,sys,tempfile,shutil,argparse
from pathlib import Path
from p3.v1.grid import CFG,RUN,DIR,ROOT
from p3.v1.evidence import ledger
from p3.v1.runtime import dump,load
from p3.recovery import digest
from publish import pack,publish,run
from delivery import ensure_source
from rotation import download
from restore import restore
from seal import cipher
from v1_transfer import remove

base=Path(os.environ['UCB_PROJ_ENV']).parent
records=base/'records-r1'
tag='results-'+RUN+'-verification'
bundle=base/'verification-r1'
parser=argparse.ArgumentParser()
parser.add_argument('--upload',action='store_true')
args=parser.parse_args()
head=run('git','rev-parse','HEAD')
evidence=ledger()
assert len(evidence['cells'])==250
counts={}
for item in evidence['cells']:
    j=item['job']
    k=j['id']
    r=item['record']
    assert r['status']=='complete' and item['provenance']['job']==j
    assert item['provenance']['commit']==item['outcome']['commit']==r['commit']
    assert item['checkpoint']['files']['state.pt']==r['hash']
    src=base/'revisions'/r['commit']/'runs'/j['stage']
    kind=j['kind']
    row=counts.setdefault(kind,dict(computed=0,verified=0,rechecked=0))
    row['computed']+=1
    receipt=records/(k+'.verified')
    if not receipt.exists():
        assert not args.upload
        continue
    remote=json.loads(receipt.read_text())
    assert remote['commit']==r['commit'] and remote['manifest']==item['manifest']
    recovery=json.loads((src/'last-recovery.json').read_text())
    assert recovery['round_trip_verified']
    item.update(remote=remote,recovery=recovery,release='results-'+j['stage'])
    dest=base/'restored'/j['stage']
    for name,expected in item['outcome']['evidence'].items():
        assert digest(dest/'jobs/0'/name)==expected
    row['verified']+=1
    check=records/(k+'.replayed')
    if not check.exists():
        assert not args.upload
        continue
    replay=json.loads(check.read_text())
    assert replay['receipt']==digest(receipt) and replay['source']==r['commit'] and replay['status']=='passed'
    item['replay']=replay
    row['rechecked']+=1

print({k:sum(row[k] for row in counts.values()) for k in ('computed','verified','rechecked')},flush=True)
if not args.upload:sys.exit(0)
cipher()
ensure_source(head)
evidence['counts']=counts
evidence['source']=head
evidence['status']='complete'
bundle.mkdir(exist_ok=True,mode=0o700)
export=bundle/'export'
export.mkdir(exist_ok=True)
dump(export/'status.json',dict(commit=head,state='complete',cells=250,run=RUN))
dump(export/'evidence.json',evidence)
for name in ['RESULTS.md','METHODS.md','STATUS.md','paired.svg','RUNBOOK.md','RUN_LEDGER.md']:
    shutil.copyfile(ROOT/'reports/v1'/name,export/name)
for name in ['protocol.json','library.json','cells.json']:
    shutil.copyfile(DIR/name,export/name)
path=bundle/'package'
assets=pack(export,path,tag,head)
manifest=digest(path/'manifest.json')
publish(tag,assets,head)
with tempfile.TemporaryDirectory(dir=bundle) as tmp:
    parts=Path(tmp)/'parts'
    parts.mkdir()
    download(tag,parts)
    restored=Path(tmp)/'restored'
    restore(parts,restored,expected_manifest=manifest)
    assert json.loads((restored/'evidence.json').read_text())==evidence
    assert all(digest(p)==digest(restored/p.name) for p in export.iterdir())
dump(bundle/'receipt.json',dict(tag=tag,manifest=manifest,source=head,cells=250))
print('All cell identities, restored checksums, replay records and evidence verified.')
