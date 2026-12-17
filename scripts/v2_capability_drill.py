"""Check restored production implementations on development patients only."""
from p3.v2.data import Cohort
from p3.v2.runtime import load
from p3.v2.recurrent import Recurrent
from p3.v2.mechanism import Mechanism
from p3.v2 import capabilities,diversity,learning
import numpy as np,torch,io
torch.set_num_threads(3)
class Test:
    def __init__(self):self.seed=1701;self.s={}
    def poll(self,*a,**kw):pass
    def finish(self,report):
        import json
        json.dumps(report,allow_nan=False)
        from p3.v2.foldverify import capability
        self.s["metrics"]=report
        stage={"direction":"explain","prefixes":"learn","patients":"intervene","people":"diverse"}[next(iter(report))]
        capability(self.s,d,e,twin,world,stage)
        b=io.BytesIO()
        torch.save(self.s,b);b.seek(0)
        torch.load(b,weights_only=True,map_location='cpu')
        print('passed',list(report),flush=True)
d=Cohort('development');e=Cohort('devworld')
d.cases=d.val[:2]
w=load('development-4',True)['model']
world=Recurrent(w,e,'cpu')
for n in (14,5):
    m=load('development-'+str(n),True)['model']
    twin=Mechanism(m,d) if n==14 else Recurrent(m,d,'cpu')
    capabilities.explain(Test(),d,twin,world)
    learning.run(Test(),d,e,twin,world)
    capabilities.intervenability(Test(),d,e,twin,world,m,w,0)
    diversity.run(Test(),d,e,twin,world,m,w)
