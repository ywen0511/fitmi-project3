import unittest
import torch
from p3.v2.policy import Actor,decode,likelihood,accounting,allowed

class TestMask(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1701)
        torch.set_num_threads(1)
    def test_joint(self):
        for space in ('library','free','matched'):
            for mode in ('sampled','deterministic'):
                net=Actor(True,space)
                y,v,_=net(torch.randn(8,3,52))
                a,t=decode(y,space,mode,torch.Generator().manual_seed(1))
                accounting(a,t,space)
                lp,entropy=likelihood(y,t,space)
                expected=torch.zeros_like(lp)
                if space!='library':
                    for i,row in enumerate(t):
                        left=180
                        for j,x in enumerate(row.tolist()):
                            if left==0:break
                            if j%10==0:daily=60
                            vals=[k for k in range(min(daily,left)+1) if space=='free' or
                                  left-k<=60*(6-j//10)+(daily-k if j%10<9 else 0)]
                            if space=='free':vals.append(61)
                            self.assertIn(x,vals)
                            expected[i]+=y[i,j,x]-torch.logsumexp(y[i,j,vals],0)
                            if x==61:break
                            daily-=x;left-=x
                    torch.testing.assert_close(expected,lp,atol=1e-4,rtol=1e-5)
                (-lp.mean()-.001*entropy.mean()).backward()
                self.assertTrue(torch.isfinite(net.actor.weight.grad).all())
    def test_stop(self):
        y=torch.zeros(1,70,62)
        y[:,:,61]=1000
        a,t=decode(y,'free','deterministic',None)
        self.assertEqual(a.sum(),0)
        self.assertEqual(int(t[0,0]),61)
        t[0,1]=1
        with self.assertRaises(ValueError):likelihood(y,t,'free')
