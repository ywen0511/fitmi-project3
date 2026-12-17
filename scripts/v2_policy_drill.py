"""A development-only integration check. No policy result or holdout score."""
from p3.v2.collect import *
from p3.v2.policy import Actor,improve
from p3.v2.belief import particles
from p3.v2.data import Cohort
from p3.v2.recurrent import Recurrent
from p3.v2.runtime import load
from p3.v2.verify import path_score,close
from p3.v2.loop import generate,assess
torch.set_num_threads(2)
torch.manual_seed(1701)
d=Cohort('development');e=Cohort('devworld')
model=load('development-14',True)['model']
world=Recurrent(load('development-4',True)['model'],e,'cpu')
ids=d.val[[0,-1]]
private=world.initial(ids)
r,u,t=zip(*(particles(model,d,i,1701) for i in ids))
bank=torch.stack(r),torch.tensor(u,dtype=torch.float64),torch.tensor(t,dtype=torch.float64)
rng=torch.Generator().manual_seed(4101)
noise=streams(1701,ids,[0,7])
for space in ['free','library','matched']:
    for recurrent in (False,True):
        net=Actor(recurrent,space)
        batch=parity(net,world,private,d,bank,world.f(noise),rng)
        from p3.v2.foldverify import reward
        reward(batch,space)
        with torch.no_grad():
            state=private
            tests=[]
            for day in range(183):
                if day%14==0:
                    state,packet=generate(world,state,np.full((len(ids),10),.25),day,True,noise[:,day,0].astype('float32'))
                    tests.append(packet['private'])
                if day<182:
                    a=batch['actions'][:,day//7,day%7].numpy() if day<168 else np.zeros((len(ids),10))
                    state,_=generate(world,state,a,day,False,noise[:,day,1].astype('float32'))
            np.testing.assert_allclose(np.stack(tests,1),batch['tests'].numpy(),atol=1e-6,rtol=1e-5)
            np.testing.assert_allclose(assess(tests[0],tests[-1])['gain'],batch['gain'].numpy(),atol=1e-6,rtol=1e-5)
        opt=torch.optim.Adam(net.parameters(),lr=.0003)
        before=net.actor.weight.detach().clone()
        stats=improve(net,opt,batch,rng,'terminal')
        assert not torch.equal(before,net.actor.weight)
        print(space,recurrent,len(stats),'parity and policy update passed',flush=True)
