"""Reconcile the local coordinator receipts and GitHub Release metadata."""
import json,sys,subprocess
from pathlib import Path
from p3.analysis import stages
from p3.recovery import Recovery,verify,digest
from publish import guard,REPO,run
guard()
releases=json.loads(run('gh','api','--hostname','github.com','--paginate','--slurp','repos/'+REPO+'/releases?per_page=100'))
published={r['tag_name']:r for page in releases for r in page if not r['draft']}
root=Path('.git/delivery')
verified=Path(sys.argv[1])/'github'
pending=[];lines=[];count=0;retired=0
for name in stages()+['analysis-v2']:
 paths=list(root.glob('*/runs/'+name+'/delivery.json'))
 assert len(paths)==1
 folder=paths[0].parent
 receipt=json.loads(paths[0].read_text())
 if receipt['state']!='uploaded' or not (verified/name/'restored/status.json').exists():
  pending.append(name);continue
 head=receipt['commit']
 status=json.loads((verified/name/'restored/status.json').read_text())
 assert status['state']=='complete' and status['commit']==head
 def link(tag):
  r=published[tag]
  assert r['target_commitish']==head and len(r['assets'])>=2 and all(x['name'].endswith('.siv') and x['size']>0 for x in r['assets'])
  return r['html_url']
 result=link('results-'+name)
 recovery=None
 if name!='pilot-smoke-v1':
  backup=json.loads((folder/'last-recovery.json').read_text())
  assert backup['round_trip_verified']
  recovery=link(backup['tag']);count+=1;retired+=backup['retired']
  for job in json.loads((folder/'jobs.json').read_text()):
   point=Recovery(job,store=folder.parent/'recovery-store',commit=head)
   newest=point.latest()
   assert newest and [newest.name,digest(newest/'snapshot.json')]==backup['generations'][point.key]
   for generation,h in backup['retained'][point.key]:
    gen=point.path/generation
    verify(gen,point.key,head)
    assert digest(gen/'snapshot.json')==h
   origin=folder.parents[1]/'.git/worker-store'
   if origin.exists():
    original=Recovery(job,store=Path(origin.read_text().strip()),commit=head)
    assert original.latest().name==newest.name
 lines.append(f'| {name} | [Results]({result}) | '+(f'[Recovery]({recovery})' if recovery else 'Synthetic smoke test')+f' | `{head[:12]}` |')
print(len(lines),'result releases,',count,'recovery receipts,',retired,'superseded coordinator generations retired. Pending:',pending)
if pending:sys.exit(75)
receipt=json.loads((verified/'verified.json').read_text())
assert receipt['stages']==34 and receipt['remote']
Path('reports/RELEASES.md').write_text('# Verified pilot releases\n\nEach result release was downloaded, decrypted and restored. The aggregate tables match the independent reconstruction. Recovery links point to the latest verified generations. All assets require the coordinator key.\n\n| Stage | Analysis or model | Latest restart | Source |\n|---|---|---|---|\n'+'\n'.join(lines)+'\n')
