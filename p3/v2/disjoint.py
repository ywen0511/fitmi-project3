"""Explicitly separate training halves with separate preprocessing and random starts."""
from .folds import cohort,train
from .runtime import load
from .grid import CFG

class Child:
    def __init__(self,parent,key,m,seed):
        self.parent=parent
        self.key=key
        parent.s.setdefault(key,{})
        self.job=dict(parent.job,model=m)
        self.seed=seed
        self.device=parent.device
    @property
    def s(self):return self.parent.s[self.key]
    @s.setter
    def s(self,data):self.parent.s[self.key]=data
    def cuda(self):
        self.parent.cuda()
        self.device=self.parent.device
    def elapsed(self):return self.parent.elapsed()
    def poll(self,milestone=False,best=False):
        self.parent.poll(milestone,best)
    def finish(self,metrics):
        self.s.update(metrics=metrics,phase='complete')
        self.parent.poll(milestone=True)

def run(c):
    spec=c.job['settings']
    winner=spec['primary'] if spec['primary']!=14 else spec['alternate']
    d={role:cohort(role,spec['fold']) for role in ('left','right')}
    if set(d['left'].train)&set(d['right'].train):raise ValueError('halves overlap')
    metrics={}
    for m in (14,winner):
        setting=load('refit-'+str(m),True)['model'].get('setting')
        for j,role in enumerate(d):
            key=f'{m}-{role}'
            child=Child(c,key,m,CFG['streams']['disjoint']+j)
            if child.s.get('phase')!='complete':train(child,d[role],m,setting)
            if child.s['model']['preproc']!=d[role].preproc:raise ValueError('wrong half')
            metrics[key]=child.s['metrics']
    c.s.update(step=sum(c.s[k]['step'] for k in metrics),examples=sum(c.s[k]['examples'] for k in metrics))
    c.finish(metrics)
