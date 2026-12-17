"""V2 coordinator and compute entry point. Run from a committed revision."""
import argparse,datetime,fcntl,json,os,shutil,signal,subprocess,sys,time,tempfile
from pathlib import Path
from p3.v2.grid import CFG,ROOT,DIR,RUN,plan,registered
from p3.v2.runtime import dump
from p3.v2.devices import free
from p3.recovery import digest
from publish import run,guard
from v2_delivery import ensure_source
from restore import restore
from rotation import download
from seal import cipher

BASE=Path(os.environ['V2_ROOT'])
REC=BASE/'records'
JOBS=registered()
HEAD=run('git','rev-parse','HEAD')
END=datetime.datetime.fromisoformat(CFG['cutoff']).timestamp()
PYTHON=sys.executable


def state(k):
    p=REC/(k+'.json')
    return json.loads(p.read_text()) if p.exists() else dict(id=k,status='planned')


def record(k,**values):
    row=state(k)
    row.update(values,updated=time.time())
    dump(REC/(k+'.json'),row)


def folder(k):
    return BASE/'revisions'/state(k)['commit']/'runs'/JOBS[k]['stage']


def lock(name):
    f=(REC/(name+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


def verified(k):
    return (REC/(k+'.verified')).exists()


def verify(k):
    ticket=lock("restore-"+k)
    src=folder(k)
    dest=BASE/'restored'/src.name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            incoming=Path(tmp)/'parts'
            incoming.mkdir()
            download('results-'+src.name,incoming)
            out=Path(tmp)/'decoded'
            restore(incoming,out,expected_manifest=digest(src/'upload/manifest.json'))
            out.rename(dest)
    meta=json.loads((dest/'status.json').read_text())
    assert meta['commit']==state(k)['commit'] and meta['state']=='complete'
    b=dest/'jobs/0'
    import torch
    for name,sha in json.loads((b/'checkpoint.json').read_text())['files'].items():
        assert digest(b/name)==sha
    obj=torch.load(b/'state.pt',weights_only=True,map_location='cpu')
    assert obj['payload']['phase']=='complete' and obj['signature'][0]==meta['commit']
    assert obj['payload']['metrics']==json.loads((b/'metrics.json').read_text())
    assert json.loads((src/'last-recovery.json').read_text())['round_trip_verified']
    dump(REC/(k+'.verified'),dict(commit=meta['commit'],manifest=digest(src/'upload/manifest.json'),time=time.time()))


def publish(keys,watch):
    cipher()
    ticket=lock("publisher-fold" if all(JOBS[k]["kind"]=="fold" for k in keys) else "publisher-parts" if all(JOBS[k]["kind"]=="partition" for k in keys) else "publisher-extension" if all(JOBS[k]["kind"]=="nuts" for k in keys) else "publisher")
    pending={}
    while True:
        for k in keys:
            if state(k)['status'] not in ('running','complete','paused','failed') or verified(k):continue
            src=folder(k)
            if not (src/'source.sha').exists():continue
            done=state(k)['status']=='complete'
            if not done and not any((src.parent/'recovery-store').glob('*/g*/snapshot.json')):continue
            if not done and (src/'last-recovery.json').exists() and time.time()-(src/'last-recovery.json').stat().st_mtime<7200:continue
            env=dict(os.environ,PYTHONPATH=str(src.parents[1]))
            def deliver(arg):
                return subprocess.run([PYTHON,str(ROOT/'scripts/v2_transfer.py'),src.name,arg],cwd=src.parents[1],env=env).returncode
            try:
                if time.time()<pending.get(k,0):continue
                quota=json.loads(run("gh","api","--hostname","github.com","rate_limit"))["resources"]["core"]
                if quota["remaining"]<110:
                    print("GitHub publication waiting for API capacity",quota["remaining"],quota["reset"],flush=True)
                    if not watch:return
                    time.sleep(min(285,max(5,quota["reset"]-time.time()+1)))
                    break
                pending[k]=time.time()+300
                if not done:
                    if not deliver('--active'):pending[k]=0
                elif not deliver('--queue'):verify(k)
            except Exception as e:
                print(k,'pending',type(e).__name__,e,flush=True)
        if not watch or time.time()>=END or all(verified(k) for k in keys):break
        time.sleep(15)


def status(keys):
    from collections import Counter
    summary=Counter(state(k)['status'] for k in keys)
    print(dict(summary),'verified',sum(verified(k) for k in keys),'seconds remaining',int(END-time.time()))
    for k in keys:
        r=state(k)
        if r['status'] not in ['planned','complete']:print(k,r['status'],r.get('reason',''))


def execute(k,gpu):
    ticket=lock(k)
    job=JOBS[k]
    if job['kind'] in ('selection','fold'):
        from p3.v2.selection import receipt
        if job['kind']=='selection':
            for name,dep in JOBS.items():
                if dep['kind'] not in ('selection','nuts','fold') and name!='posterior':receipt(name)
        else:
            for name in job['dependencies']:receipt(name)
    if job["kind"]=="fold":
        from p3.v2.folds import authorize
        authorize(job)
    r=state(k)
    if r['status']=='complete':return
    revision=r.get('commit',HEAD)
    source=BASE/'revisions'/revision
    if revision!=HEAD:
        # Check dependencies with the current verifier. The worker and all
        # its imports must still originate from the original immutable tree.
        assert r['status']=='paused' and job.get('access')=='development'
        assert len(revision)==40 and all(x in '0123456789abcdef' for x in revision)
        assert source.resolve()==source and source.is_dir()
        assert run('git','-C',str(source),'rev-parse','HEAD')==revision
        assert not run('git','-C',str(source),'status','--porcelain','--untracked-files=no')
        assert json.loads((source/'runs'/job['stage']/'jobs.json').read_text())==[job]
        assert (source/'runs'/job['stage']/'source.sha').read_text().strip()==revision
        print('Verified development dependencies before pinned resume',HEAD,revision,flush=True)
    if r.get('pid') and Path('/proc/'+str(r['pid'])).exists():raise SystemExit('Worker still active')
    stage=job['stage']
    f=source/'runs'/stage
    work=f/'work/0'
    out=f/'export/jobs/0'
    for p in [work,out]:p.mkdir(exist_ok=True,parents=True)
    previous=work/'STOP'
    if previous.exists():previous.rename(work/('paused-'+str(time.time_ns())))
    dump(f/'jobs.json',[job])
    (f/'source.sha').write_text(revision+'\n')
    env={k:v for k,v in os.environ.items() if k not in ('GH_TOKEN','GITHUB_TOKEN','P3_RELEASE_KEY_FILE','SSH_AUTH_SOCK')}
    env.update(PYTHONPATH=str(source),P3_STAGE=stage,P3_WORK=str(work),P3_EXPORT=str(out),P3_JOB_INDEX='0',CUDA_VISIBLE_DEVICES=gpu or '',P3_JOB_NAME='ucb_proj')
    start=time.time()
    with (work/'worker.log').open('a') as log:
        proc=subprocess.Popen([PYTHON,'scripts/dispatch.py',stage,'0','workers/v2.py'],cwd=source,env=env,stdout=log,stderr=log,start_new_session=True)
        record(k,commit=revision,status='running',pid=proc.pid,started=start,job='ucb_proj',attempt=r.get('attempt',0)+1,device=gpu or 'cpu')
        until=min(END,start+14400)
        while proc.poll() is None:
            if time.time()>until-300:(work/'STOP').touch()
            if time.time()>=until:os.killpg(proc.pid,signal.SIGTERM)
            time.sleep(1)
    result=out/'outcome.json'
    if proc.returncode==0:
        subprocess.run([PYTHON,'scripts/finish.py',stage,'--index-only'],cwd=source,env=env,check=True)
        record(k,status='complete',pid=None,elapsed=time.time()-start,hash=digest(out/'state.pt'))
    elif result.exists() and json.loads(result.read_text())['exit']==75 or previous.exists():
        record(k,status='paused',pid=None,reason='checkpoint or device change')
    else:record(k,status='failed',pid=None,reason='worker exit. inspect restricted work log')


def compute(keys,watch):
    ticket=lock('compute-' + keys[0])
    assert ROOT==BASE/'revisions'/HEAD and not run('git','status','--porcelain','--untracked-files=no')
    while time.time()<END-300:
        ready=[k for k in keys if state(k)['status'] in ('planned','paused') and all(state(x)['status']=='complete' for x in JOBS[k]['dependencies'])]
        if not ready:break
        progress=False
        for k in ready:
            gpu=None
            if JOBS[k]['gpu']:
                candidates=free()
                if not candidates:continue
                gpu=candidates[0]
            try:execute(k,gpu)
            except BlockingIOError:continue
            progress=True
            break
        if not progress:
            if not watch:break
            time.sleep(60)
    status(keys)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices='plan preflight run status resume verify publish'.split())
    parser.add_argument('keys',nargs='*',choices=None)
    parser.add_argument('--watch',action='store_true')
    a=parser.parse_args()
    plan()
    if run("git","branch","--show-current")!="codex/project3-v2":raise SystemExit("V2 branch required")
    if run("git","remote","get-url","--push","origin")!="https://github.com/ywen0511/fitmi-project3.git":raise SystemExit("Invalid V2 repository")
    keys=a.keys or list(JOBS)
    if a.mode in ("run","resume") and not a.keys:raise SystemExit("Specify reviewed, ready cell IDs")
    assert set(keys)<=JOBS.keys()
    if a.mode=="plan":pass
    elif a.mode=='status':status(keys)
    elif a.mode=='preflight':
        subprocess.run([PYTHON,'-m','unittest','discover','-s','tests'],check=True)
        subprocess.run([PYTHON,'scripts/v2_weights.py'],check=True)
        subprocess.run([PYTHON,'scripts/v2_probe.py',str(BASE/'probe.json')],check=True)
    elif a.mode in ('run','resume'):compute(keys,a.watch)
    elif a.mode=='publish':publish(keys,a.watch)
    elif a.mode=='verify':
        for k in keys:
            if state(k)['status']!='complete':raise SystemExit('missing cell '+k)
            verify(k)
            if JOBS[k]["kind"] in ("selection","partition","fold"):
                from p3.v2.lateverify import run as replay
            else:from p3.v2.verify import run as replay
            replay(k)
        status(keys)
