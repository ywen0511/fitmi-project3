"""Development fixtures for ranking, reachability, causality and interruption."""
import itertools,sys,numpy as np,torch
from p3.v1.analysis import rank_test,direction
from p3.v1.ppo import Policy,choose,likelihood
from p3.v1.schedule import build,plan
from v1_drill import drill


def analysis(c):
    names=list('abcedfghi')
    for j in range(c.s.get('step',0),4):
        gain=np.repeat(np.arange(9.)[:,None],30,axis=1)
        idx=np.random.randint(0,30,(2000,30))
        r=rank_test((-1)**j*gain,gain,names,idx)
        assert abs(r['rho']-(-1)**j)<1e-12
        assert r['direction']==('negative' if j%2 else 'positive')
        assert len(r['reversals'])==(36 if j%2 else 0)
        assert direction([0.,1.])=='uncertain'
        c.s.setdefault('rows',[]).append(r)
        c.s['step']=j+1
        c.poll(milestone=True)


def reach():
    allowed={a for a in itertools.product(range(3),repeat=4) if sum(a)<=3 and sum(a[:2])<=2 and sum(a[2:])<=2}
    reached=set()
    for a in allowed:
        x=np.zeros(70,int);x[[0,1,10,11]]=a
        assert np.array_equal(build(x,2,3).ravel(),x)
        logits=torch.full((1,70,62),-1e6)
        logits[0,torch.arange(70),torch.tensor(x)]=0.
        actions,tok=choose(logits,False,'mode')
        assert likelihood(logits,tok,False)[0].item()==0.
        reached.add(tuple(actions[0,:2,:2].flatten().tolist()))
    assert reached==allowed
    assert not build([61]+[1]*69).any()
    print(len(reached),'reachable cases')


if __name__=='__main__':
    torch.set_num_threads(1)
    reach()
    drill('first-seed',analysis,2)
