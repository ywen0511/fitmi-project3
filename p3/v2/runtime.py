"""Shared V2 worker lifecycle. No publishing or key access."""
import json,os,random,resource,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from p3.recovery import Recovery,digest
from .grid import stage_name,CFG,ROOT,RUN
from .devices import alone


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True,indent=2))
    os.replace(tmp,path)


class SharedRecovery(Recovery):
    """Retry a transient stale directory handle during authenticated rotation."""
    def generations(self):
        import errno
        for attempt in range(7):
            try:return super().generations()
            except OSError as exc:
                if exc.errno!=errno.ESTALE or attempt==6:raise
                time.sleep(.1*(2**attempt))

class Cell:
    def __init__(self,job,store=None,work=None):
        self.job=job
        self.rec=SharedRecovery(job,**({'store':store} if store else {}))
        self.root=Path(work or os.environ['P3_WORK'])
        self.out=Path(work or os.environ['P3_EXPORT'])
        self.gpu=job['gpu']
        self.seed=job['seed']
        self.start=time.time()
        self.deadline=min(self.start+13200,datetime.fromisoformat(CFG['cutoff']).timestamp()-60)
        self.signature=[self.rec.commit,self.rec.key,job['inputs'],job['config']]
        self.device='cpu'
        self.gpu_start=None
        self.previous=0.
        self.gpu_time=0.
        self.last_poll=0
        self.last=self.rec.latest()
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.s={}
        if self.last:
            state=torch.load(self.last/'state.pt',map_location='cpu',weights_only=True)
            assert state['signature']==self.signature
            self.s=state['payload']
            self.previous=state['seconds']
            self.gpu_time=state['gpu_seconds']
            torch.set_rng_state(state['torch'])
            random.setstate(state['random'])
            n=state['numpy']
            np.random.set_state((n[0],np.asarray(n[1],np.uint32),*n[2:]))
            self.cuda_rng=state.get('cuda')
    def cuda(self):
        if self.device=='cuda':return
        assert self.gpu
        uuid=os.environ['CUDA_VISIBLE_DEVICES']
        from .devices import free
        if uuid not in free():raise SystemExit(75)
        self.gpu_start=time.time()
        self.device='cuda'
        assert torch.cuda.device_count()==1
        if getattr(self,'cuda_rng',None) is not None:torch.cuda.set_rng_state(self.cuda_rng)
    def elapsed(self):
        return self.previous+time.time()-self.start
    def gpu_seconds(self):
        return self.gpu_time+(time.time()-self.gpu_start if self.gpu_start else 0.)
    def save(self,best=False):
        n=np.random.get_state()
        state=dict(signature=self.signature,payload=self.s,seconds=self.elapsed(),gpu_seconds=self.gpu_seconds(),
                   torch=torch.get_rng_state(),random=random.getstate(),numpy=(n[0],n[1].tolist(),*n[2:]),
                   cuda=torch.cuda.get_rng_state() if self.gpu_start else None)
        def write(path):
            torch.save(state,path/'state.pt')
            if self.s.get('rows'):
                with (path/'results.jsonl').open('w') as f:
                    for r in self.s['rows']:print(json.dumps(r,allow_nan=False),file=f)
        self.last=self.rec.save(dict(step=self.s.get('step',0),rows=len(self.s.get('rows',[])),phase=self.s.get('phase','working')),write,is_best=bool(best))
    def poll(self,milestone=False,best=False):
        pause=self.rec.stopping() or time.time()>=self.deadline
        if self.gpu_start and time.time()-self.last_poll>2:
            self.last_poll=time.time()
            from .devices import query
            for uid,util,mem in query("gpu","uuid,utilization.gpu,memory.used"):
                if uid==os.environ["CUDA_VISIBLE_DEVICES"]:
                    self.s.setdefault("telemetry",[]).append([self.elapsed(),int(util),int(mem)])
            pause |= not alone(os.environ['CUDA_VISIBLE_DEVICES'])
        if pause or milestone or best or self.rec.due():self.save(best)
        if pause or self.rec.stopping():raise SystemExit(75)
    def finish(self,metrics):
        self.s['phase']='complete'
        self.s['metrics']=metrics
        self.save()
        for f in ['state.pt','results.jsonl']:
            if (self.last/f).exists():shutil.copyfile(self.last/f,self.out/f)
        assert torch.load(self.out/'state.pt',weights_only=True,map_location='cpu')['signature']==self.signature
        size=(self.out/'state.pt').stat().st_size
        usage=shutil.disk_usage(self.out)
        provenance=dict(commit=self.rec.commit,job=self.job,signature=self.signature,
                        host_class='RTX PRO 6000 Blackwell',device='cuda' if self.gpu_seconds() else self.device,started=datetime.fromtimestamp(self.start,timezone.utc).isoformat(),
                        ended=now(),seconds=self.elapsed(),gpu_hours=self.gpu_seconds()/3600,
                        gpu_peak=torch.cuda.max_memory_allocated() if self.gpu_start else self.s.get('peak'),
                        ram_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        free=usage.free,used=usage.used,estimated_next_write=2*size,quota=os.getenv('P3_QUOTA_BYTES','unreported'),
                        examples=self.s.get('examples',0),steps=self.s.get('step',0),validation=self.s.get('curve',[]),
                        selected=self.s.get('selected'),initialization=self.s.get('lineage','fresh'))
        dump(self.out/'metrics.json',metrics)
        dump(self.out/'provenance.json',provenance)
        dump(self.out/'checkpoint.json',dict(files={p.name:digest(p) for p in self.out.iterdir() if p.name in ['state.pt','results.jsonl']},
             reload_command='python scripts/v2.py verify '+self.job['id']))


def load(key,restored=False):
    base=Path(os.environ['V2_ROOT'])
    r=json.loads((base/'records'/(key+'.json')).read_text())
    assert r['status']=='complete'
    stage=stage_name(key)
    src=base/'restored'/stage if restored else base/'revisions'/r['commit']/'runs'/stage/'export'
    p=src/'jobs/0/state.pt'
    assert digest(p)==r['hash']
    state=torch.load(p,map_location='cpu',weights_only=True)
    assert state['signature'][0]==r['commit'] and state['payload']['phase']=='complete'
    return state['payload']
