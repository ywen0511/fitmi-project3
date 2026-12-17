"""Force a stop at a weekly boundary, deserialize with no live model state and replay."""
import tempfile,torch
from pathlib import Path
from p3.v2.scheduling import full
from p3.v2.runtime import load
from p3.v2.recurrent import Recurrent
from p3.v2.data import Cohort

def identical(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for u,v in zip(a,b):identical(u,v)
    elif isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0.,atol=0.)
    else:assert a==b

class Stop(Exception):pass
class Trial:
    def __init__(self,path,cut=0):
        self.path=path
        self.seed=1701
        self.s=torch.load(path,weights_only=True,map_location='cpu') if path.exists() else {}
        self.cut=cut
    def poll(self):
        if self.s['current']['day']==self.cut:
            torch.save(self.s,self.path)
            raise Stop()

def execute(c):
    d=Cohort('development')
    world=Recurrent(load('development-4',True)['model'],Cohort('devworld'),'cpu',torch.float64)
    model=Recurrent(load('development-5',True)['model'],d,'cpu',torch.float64)
    return full(c,world,model,list(map(int,d.val[[0,-1]])),3,'updated')
if __name__=='__main__':
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        a=Path(tmp)/'state.pt'
        try:execute(Trial(a,84))
        except Stop:pass
        else:raise RuntimeError('interruption missed')
        recovered=execute(Trial(a))
        original=execute(Trial(Path(tmp)/'scratch.pt'))
        identical(recovered,original)
        print('Week 12 interruption passed with exact full-path replay')
