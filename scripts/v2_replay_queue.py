"""Each reconstructed accelerator fit runs in a fresh process on the compute host."""
import os,sys,time,json,subprocess,datetime
from pathlib import Path
from p3.v2.grid import registered,CFG,ROOT
from p3.v2.devices import free
from p3.recovery import digest

def run(device):
    assert device in ('cpu','cuda')
    base=Path(os.environ['V2_ROOT'])
    rec=base/'records'
    code=digest(ROOT/'p3/v2/verify.py')
    work=base/'checks'/code
    work.mkdir(exist_ok=True,parents=True)
    done=set()
    jobs=registered()
    def cuda(j):return j['kind']=='native' or j['model'] in (9,15) or j['kind']=='fixed' and j['gpu']
    def ready(k):
        family=jobs[k]['kind']
        needs=[k]
        if family in ('refit','screen','milestone'):needs+=jobs[k]['dependencies']
        if family=='fixed':needs+=['refit-'+str(jobs[k]['model'])]
        return all((rec/(dep+'.verified')).exists() for dep in needs)
    keys=[k for k,j in jobs.items() if cuda(j)==(device=='cuda') and j['kind']!='selection' and k!='posterior']
    while time.time()<datetime.datetime.fromisoformat(CFG['cutoff']).timestamp()-300:
        pending=False
        for k in keys:
            if k in done:continue
            path=rec/(k+'.replayed')
            if path.exists():
                r=json.loads(path.read_text())
                if r['verifier']==code and r['hash']==json.loads((rec/(k+'.json')).read_text())['hash']:
                    done.add(k);continue
            pending=True
            if not ready(k):continue
            if device=='cuda' and not free():break
            log=work/(k+'.log')
            with log.open('a') as f:
                ret=subprocess.call([sys.executable,'scripts/v2.py','verify',k],stdout=f,stderr=f)
            if ret==75:break
            print(k,'failed' if ret else 'replayed',flush=True)
            done.add(k)
        if not pending:return
        time.sleep(35)
if __name__=='__main__':run(sys.argv[1])
