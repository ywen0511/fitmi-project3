"""Guarded worker queue. No device leases, no hidden status overrides."""
import argparse,datetime,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from p3.v2.grid import DIR,CFG,registered,ROOT
from p3.v2.devices import free
from p3.v2.lateverify import code
from p3.v2.rescore import check

base=Path(os.environ['V2_ROOT'])
rec=base/'records'
jobs=registered()
cutoff=datetime.datetime.fromisoformat(CFG['cutoff']).timestamp()-300
def read(path):
    return json.loads(path.read_text()) if path.exists() else {}
def state(k):
    return read(rec/(k+'.json'))
def replayed(k):
    v=read(rec/(k+'.replayed'))
    return v.get('verifier')==code(k) and v.get('run')==CFG['run'] and v.get('hash')==state(k).get('hash') and bool(v.get('result'))
def prerequisites(k):
    if k=='selection':
        return [n for n,a in jobs.items() if a['kind'] not in ('selection','fold','nuts') and n!='posterior']
    return jobs[k]['dependencies']
def priority(k):
    r=jobs[k]['settings']
    stage=r.get('stage')
    if stage=='fit' and 'world' in r:cost=0
    elif stage=='fit' and r.get('slot') in (0,6,3,4):cost=1
    elif stage=='fit' and 'slot' in r:cost=2
    elif stage=='feedback':cost=3
    elif stage=='fit':cost=4
    elif stage=='parity':cost=5
    elif stage in ('conditional','updated','frozen','history'):cost=1
    elif stage=='fork':cost=7
    else:cost=6
    if r.get('slot')==8 and stage in ('fit','feedback','fork'):
        return 1700,-r.get('fold',1),cost,k
    return r.get('seed',1701),-r.get('fold',1),cost,k

def queue(mode):
    folder=base/'orchestration'/ROOT.name
    folder.mkdir(parents=True,exist_ok=True)
    guard=(rec/('orchestration-'+mode+'.lock')).open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    keys=['selection'] if mode=='selection' else sorted((k for k,j in jobs.items() if j['kind']=='fold' and
         j['access']==mode and not j['settings']['exclusion']),key=priority)
    check(keys,'missing expanded jobs')
    if mode=='holdout':check((DIR/'paired.lock').exists(),'selection lock required')
    running={};failed=set()
    while time.time()<cutoff:
        for k,(proc,action,gpu) in list(running.items()):
            rc=proc.poll()
            if rc is None:continue
            del running[k]
            if rc not in (0,75) or state(k).get('status')=='failed':failed.add(k)
            print(k,action,rc,flush=True)
        done={k for k in keys if replayed(k)}
        if len(done)==len(keys):return
        pending=[k for k in keys if k not in running and k not in done and k not in failed]
        active=sum(1 for p,a,g in running.values() if not g)
        external=[k for k in pending if state(k).get('status')=='running']
        active+=sum(not jobs[k]['gpu'] for k in external)
        started=False
        cuda_jobs=sum(int(g) for p,a,g in running.values())+sum(jobs[k]['gpu'] for k in external)
        busy=False
        for k in sorted(pending,key=lambda x:(state(x).get('status')!='complete',priority(x))):
            r=state(k)
            phase=r.get('status','planned')
            if phase=='failed':
                failed.add(k)
                continue
            if phase=='complete':
                if not (rec/(k+'.verified')).exists():continue
                action='verify'
            elif phase in ('paused','planned'):
                if not all(replayed(dep) for dep in prerequisites(k)):continue

                action='resume' if phase=='paused' else 'run'
            else:continue
            gpu=jobs[k]['gpu']
            if action=='verify' and 'method' in jobs[k]['settings'] and mode=='development':
                # Training record reconstruction is CPU-only. Hide the devices.
                gpu=False
            if gpu:
                if busy or cuda_jobs>=7:continue
                if not free():
                    busy=True
                    continue
            if not gpu and active>=10:continue
            work=ROOT
            if action=='resume' and mode!='development':
                work=base/'revisions'/r['commit']
                check(work.is_dir() and subprocess.check_output(['git','rev-parse','HEAD'],cwd=work,text=True).strip()==r['commit'],'missing pinned revision')
            with (folder/(k+'.log')).open('a') as log:
                p=subprocess.Popen([sys.executable,'scripts/v2.py',action,k],stdout=log,stderr=log,cwd=work,env=dict(os.environ,PYTHONPATH=str(work),**({} if gpu else {"CUDA_VISIBLE_DEVICES":""})))
            running[k]=p,action,gpu
            print(k,action,'launched',p.pid,flush=True)
            started=True
            if gpu:
                cuda_jobs+=1
                time.sleep(17)
            else:active+=1
            if time.time()>=cutoff:break
        if not running and not pending and failed:raise SystemExit('failed cells require review')
        time.sleep(6 if started else 30)
    for p,_,_ in running.values():p.wait()
    raise SystemExit('budget expired with pending cells')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['selection','development','holdout'])
    arg=parser.parse_args()
    queue(arg.mode)

