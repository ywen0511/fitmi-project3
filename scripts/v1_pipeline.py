"""Persistent dependency scheduler. No CUDA contexts in this process."""
import concurrent.futures as futures
import os,time,sys,subprocess
from v1 import BASE,HEAD,ROOT,REC,END,JOBS,state,execute,lock,free,record,status


def main():
    lease=lock('replications')
    assert ROOT==BASE/'revisions'/HEAD
    active={}
    with futures.ThreadPoolExecutor(max_workers=22) as pool:
        while time.time()<END-300:
            for key in list(active):
                f,_=active[key]
                if f.done():
                    try:f.result()
                    except BaseException as ex:print(key,type(ex).__name__,flush=True)
                    del active[key]
            states={k:state(k)['status'] for k in JOBS}
            if all(s=='complete' for s in states.values()):break
            ready=[]
            for k,j in JOBS.items():
                if states[k] not in ('planned','paused') or k in active:continue
                if not all(states[d]=='complete' for d in j['dependencies']):continue
                if k in ('control-s1','control-s2','control-exclude-family') and not all(
                        states[x]=='complete' for x in JOBS if x.startswith('cem-') and x.endswith('1701')):continue
                if state(k).get('commit',HEAD)!=HEAD:continue
                ready.append(k)
            devices=None
            for key in ready:
                if len(active)>=22:break
                job=JOBS[key]
                device=None
                if job['gpu'] and (job['kind'] in ('fit','tune','ppo','native','environment') or key=='control-disjoint'):
                    if devices is None:devices=[u for u in free() if u not in [item[1] for item in active.values()]]
                    if not devices:continue
                    device=devices.pop(0)
                print(key,'dispatch',flush=True)
                active[key]=(pool.submit(execute,key,device),device)
            if not active and not ready and 'running' not in states.values():break
            time.sleep(12)
    status(list(JOBS))


if __name__=='__main__':main()
