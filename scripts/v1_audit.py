"""Independent replay of each eligible restored cell on the compute node."""
import time,os,datetime,sys
import fcntl
from v1_replay import records,read,replay,native,Cohort,jobs,base,dump,digest,CFG
assert not any(os.getenv(key) for key in ('GITHUB_TOKEN','GH_TOKEN','P3_RELEASE_KEY_FILE'))
lease=(records/'auditor.lock').open('a')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
native.load=read
end=datetime.datetime.fromisoformat(CFG['cutoff']).timestamp()
d,e=Cohort(),Cohort('environment')
patient=None
failed=set()
while time.time()<end:
    verified={k for k in jobs if (records/(k+'.verified')).exists()}
    if 'environment' in verified and patient is None:patient=read('environment')['model']
    for key,j in jobs.items():
        if key not in verified or key in failed or patient is None:continue
        if not set(j['dependencies'])<=verified:continue
        if j['model'] in ('chronos','qwen') and 'native-'+j['model'] not in verified:continue
        if j['kind']=='analysis' and not all((records/(k+'.replayed')).exists() for k in j['dependencies']):continue
        path=records/(key+'.replayed')
        if path.exists():continue
        try:
            info=replay(key,d,e,patient)
            info['receipt']=digest(records/(key+'.verified'))
            dump(path,info)
            print(key,'passed',flush=True)
        except Exception as err:
            import traceback
            traceback.print_exc()
            print(key,'audit pending',type(err).__name__,flush=True)
            failed.add(key)
    if len(verified)==len(jobs):break
    time.sleep(25)
