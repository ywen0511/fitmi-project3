"""Coordinate retries across all revision-pinned publishing checkouts."""
import os,sys,subprocess,time,json,fcntl
from pathlib import Path
from p3.analysis import stages
root=Path.cwd();os.umask(0o077)
lock=(root/'.git/coordinator.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=time.time()+72*3600
while time.time()<deadline:
 records=sorted((root/'.git/delivery').glob('*/runs/*/delivery.json'))
 pending=[p for p in records if json.loads(p.read_text())['state']=='pending']
 print(time.time(),'queued',len(records),'pending',len(pending),flush=True)
 if len(records)>=len(stages())+1 and not pending:break
 if pending and subprocess.call(['gh','auth','status','-h','github.com'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0 and subprocess.call(['bash','scripts/private.sh'])==0:
  for state in pending:
   folder=state.parent;repo=folder.parents[1]
   env=dict(os.environ,PYTHONPATH=str(repo))
   rc=subprocess.call([sys.executable,'scripts/delivery.py',folder.name,'--once'],cwd=repo,env=env)
   if rc not in (0,75):print('Check delivery',folder.name,rc,flush=True)
   time.sleep(2)
 time.sleep(300)
