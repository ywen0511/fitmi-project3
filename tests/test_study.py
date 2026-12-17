import unittest,numpy as np,torch
from p3.study import history,dose,Encoder
from p3.sim import plans
from p3.protocol import validate
class Checks(unittest.TestCase):
 def test_prefix(self):
  a=np.ones((12,13));a[:,2]=a[:,3]=np.arange(12);a[:,6]=60
  p=np.ones((20,12));p[:,9]=100
  def run():return history(a,p,5,np.zeros(2),np.ones(2))[0]
  old=run();a[5:,4:6]=999
  np.testing.assert_equal(old,run())
 def test_budget(self):
  for r in plans():
   self.assertEqual(validate(r).sum(),4320)
  self.assertEqual(dose(0,1,1,1),0.)
  self.assertEqual(dose(60,5,2,1),2.073)
 def test_resume(self):
  for n in ['GRU','Transformer','PatchTST','Mamba-3']:
   a=Encoder(n);b=Encoder(n);b.load_state_dict(a.state_dict())
   x=torch.ones(2,20,24,9);p=torch.ones(20,12)
   torch.testing.assert_close(a(x,p),b(x,p))
