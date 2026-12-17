from p3.v2.fork import *
from p3.v2.recurrent import Recurrent
from p3.v2.data import Cohort
from v2_fold_drill import identical
class Context:
    seed=1701
    s={}
    def poll(self):pass
torch.set_num_threads(2)
d=Cohort('development');e=Cohort('devworld')
world=Recurrent(load('development-4',True)['model'],e,'cpu',torch.float64)
twin=Recurrent(load('development-5',True)['model'],d,'cpu',torch.float64)
c=Context()
rates=support(d)
group=next(groups(d,d.val[:2]))
pre=prepare(twin,world,group,c.seed,rates,c.poll)
def execute(mode,level):return continue_path(c,world,group,pre,rates,mode,level)
a=execute('updated',0)
identical(a,execute('updated',0))
b=execute('updated',2)
assert torch.equal(execute('frozen',0)['minutes'],execute('frozen',2)['minutes'])
execute('shuffled',0);execute('shuffled',2)
print('Full development fork replay passed')
