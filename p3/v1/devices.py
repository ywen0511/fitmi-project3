"""No reservations. Query again at the point where a GPU is needed."""
import os,subprocess,time
ALLOW=tuple(os.environ.get("V1_ALLOWED","").split(","))
def query(name,cols):
    lines=subprocess.check_output(['nvidia-smi','--query-'+name+'='+cols,'--format=csv,noheader,nounits'],text=True)
    return [[x.strip() for x in r.split(',')] for r in lines.splitlines() if r.strip()]
def free():
    allowed=os.environ.get('CUDA_VISIBLE_DEVICES')
    occupied={u for u,p in query('compute-apps','gpu_uuid,pid')}
    return [u for i,u,m,b in query('gpu','index,uuid,memory.used,utilization.gpu')
            if u in ALLOW and u not in occupied and m=='0' and b=='0'
            and (allowed is None or u in allowed.split(',') or i in allowed.split(','))]
def alone(u):
    return all(uuid!=u or int(pid)==os.getpid() for uuid,pid in query('compute-apps','gpu_uuid,pid'))
