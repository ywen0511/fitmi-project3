"""Copy immutable recovery generations into a real directory for verified rotation."""
from p3.recovery import Recovery,verify
from pathlib import Path
import sys,shutil,json,os,tempfile
root=Path(sys.argv[1]).resolve()
target=Path(sys.argv[2]).resolve()
store=target/'runs/recovery-store'
if store.is_symlink():
 assert store.resolve()==root
 store.unlink()
store.mkdir(mode=0o700,exist_ok=True)
for jobs in target.glob('runs/*/jobs.json'):
 if (jobs.parent/'last-recovery.json').exists() and (jobs.parent/'delivery.json').exists() and json.loads((jobs.parent/'delivery.json').read_text())['state']=='uploaded':continue
 for job in json.loads(jobs.read_text()):
  point=Recovery(job,store=root,commit=target.name)
  for p in point.generations():
   dest=store/point.key/p.name
   if dest.exists():continue
   dest.parent.mkdir(mode=0o700,exist_ok=True)
   with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    copy=Path(tmp)/p.name
    shutil.copytree(p,copy,symlinks=True)
    verify(copy,point.key,point.commit)
    os.rename(copy,dest)
