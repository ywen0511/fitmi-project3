import unittest,copy,torch,numpy as np
from p3.control import *
class Toy:
 mean=np.array([3.,3.]);sd=np.ones(2);ids=np.arange(10)
 rows={1:np.empty((0,13))}
class Control(unittest.TestCase):
 def test_plan_and_update(self):
  p=np.tile([.25,.4,.03,60.,.15,.0008,.1,0.,0.,200.,0.,.024],(20,1))
  d=Toy()
  e=Evaluator(d,1,p,p);e.assess(0);f=copy.deepcopy(e);f.p[:,0]+=2
  np.testing.assert_equal(e.features(0),f.features(0))
  a=plan(e.b,e.bt,e.t,d,0,np.random.default_rng(17))
  assert a.sum()==180
  for m in (False,True):
   policy=Policy(m);opt=torch.optim.Adam(policy.parameters())
   update_ppo(d,policy,opt,[1],[p],1)
   other=copy.deepcopy(policy)
   assert episode(d,1,p,p,'ppo',policy)['actions']==episode(d,1,p,p,'ppo',other)['actions']
  for v in [e,copy.deepcopy(e)]:
   v.apply(0,a)
   for day in range(7,168,7):v.assess(day);v.apply(day,CHOICES[0])
   res=v.result();assert len(res['assessments'])==14
   if v is e:first=res
   else:assert res==first
