"""Restore release parts and verify manifests before recomputing all tables."""
import sys,os,json,tempfile,subprocess,time
from pathlib import Path
from publish import sha,guard,release
from restore import restore
from seal import seal
from p3.analysis import stages,analyze
from p3.recovery import Recovery
from rotation import select,rotate
import shutil

def restore_one(folder,dest,remote):
 name=folder.name
 parts=folder/'upload'
 if remote:
  assert json.loads((folder/'delivery.json').read_text())['state']=='uploaded'
  guard()
 with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
  incoming=Path(tmp)/'parts';incoming.mkdir()
  if remote:
   release('download','results-'+name,'--dir',str(incoming));guard()
  else:
   seal([p for p in parts.iterdir() if p.is_file()],incoming)
  restored=Path(tmp)/'restored'
  restore(incoming,restored,expected_manifest=sha(parts/'manifest.json'))
  assert json.loads((restored/'status.json').read_text())['stage']==name
  restored.rename(dest)
def cleanup(folder,store):
 receipt=folder/'last-recovery.json'
 if not receipt.exists():return
 obj=json.loads(receipt.read_text())
 if not obj.get('round_trip_verified'):return
 for job in json.loads((folder/'jobs.json').read_text()):
  rec=Recovery(job,store=store,commit=(folder/'source.sha').read_text().strip())
  keep,best,retire=select(rec)
  if not keep or [[p.name,sha(p/'snapshot.json')] for p in keep]!=obj['retained'].get(rec.key):continue
  rotate({rec.key:(rec,keep,best,retire)})
def audit(base,remote,final):
 repo=Path.cwd();root=repo/'.git';dest=base/('github' if remote else 'sealed')
 pending=[]
 for name in stages()+(['analysis-v2'] if final else []):
  target=dest/name/'restored';target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():continue
  if remote:
   paths=list((root/'delivery').glob('*/runs/'+name+'/delivery.json'))
   if len(paths)!=1 or json.loads(paths[0].read_text())['state']!='uploaded':pending.append(name);continue
   src=paths[0].parent
  else:
   src=root/'private'/name
   if not (src/'upload/manifest.json').exists():pending.append(name);continue
  restore_one(src,target,remote)
  if remote:
   cleanup(src,root/'private/recovery-store')
   original=src.parents[1]/'.git/worker-store'
   if original.exists():cleanup(src,Path(original.read_text().strip()))
 if pending:
  print('Pending',pending,flush=True)
  return False
 recomputed=dest/'recomputed'
 analyze(dest,recomputed)
 if final:
  for f in recomputed.iterdir():
   assert sha(f)==sha(dest/'analysis-v2/restored/jobs/0'/f.name),f.name
  (dest/'verified.json').write_text(json.dumps(dict(verified=time.time(),stages=len(stages())+1,remote=remote)))
 print('Recomputation passed',flush=True)
 return True
if __name__=='__main__':
 os.umask(0o077)
 ok=audit(Path(sys.argv[1]),'--remote' in sys.argv,'--final' in sys.argv)
 sys.exit(0 if ok else 75)
