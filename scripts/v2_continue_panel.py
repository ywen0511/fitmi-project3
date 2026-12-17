"""Safe handover from the sequential panel job to patient partitions, then reassembly."""
import os,sys,json,time,subprocess,datetime,fcntl
from pathlib import Path
from p3.v2.grid import DIR,CFG,registered,ROOT
from p3.v2.rescore import check
from p3.recovery import Recovery,digest

b=Path(os.environ['V2_ROOT'])
rec=b/'records'
spec=json.loads((DIR/'panel_partitions.json').read_text())
pin=spec['original']
jobs=registered()
key=spec['cell']
job=jobs[key]
deadline=datetime.datetime.fromisoformat(CFG['cutoff']).timestamp()-300
def read(path):return json.loads(path.read_text())
def wait(predicate):
    while time.time()<deadline:
        if predicate():return
        time.sleep(40)
    raise SystemExit('study time exhausted')

def migrate():
    dest=b/'attempts'/pin/(key+'.json')
    if dest.exists():
        check(read(dest)['status']=='paused','unexpected previous attempt')
        return
    old=b/'revisions'/pin/'runs'
    src=rec/(key+'.json')
    wait(lambda:(old/job['stage']/'last-recovery.json').exists())
    with (rec/(key+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=read(src)
        check(prior['commit']==pin and prior['status']=='paused' and prior['pid'] is None,'active worker')
        check(read(old/job['stage']/'jobs.json')==[job],'unexpected change to the locked comparison')
        point=Recovery(job,store=old/'recovery-store',commit=pin)
        last=point.latest()
        proof=read(old/job['stage']/'last-recovery.json')
        check(proof['round_trip_verified'] and proof['generations'][point.key]==[last.name,digest(last/'snapshot.json')],'wrong snapshot')
        dest.parent.mkdir(parents=True,exist_ok=True)
        check(not dest.exists(),'existing attempt')
        src.rename(dest)
        print('Recorded original encrypted checkpoint and paused attempt',flush=True)

def call(mode,k,extra=()):
    args=[sys.executable,'scripts/v2.py',mode,k,*extra]
    subprocess.run(args,check=True,cwd=ROOT)
    if mode in ('resume','run'):check(read(rec/(k+'.json'))['status']=='complete','worker failed '+k)

if __name__=='__main__':
    with (rec/'partition-transition.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        migrate()
        call('resume','panelpart-0',['--watch'])
        for n in range(7):
            k='panelpart-'+str(n)
            wait(lambda:(rec/(k+'.verified')).exists())
            call('verify',k)
        call('run',key,['--watch'])
