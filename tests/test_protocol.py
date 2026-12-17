import unittest,sys,tempfile,json
from pathlib import Path
import numpy as np
from p3.protocol import *
from p3.cohort import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
from publish import pack
from restore import restore
class Checks(unittest.TestCase):
    def test_plans(self):
        for i in range(8):
            a=fixed('P'+str(i),(3,12))
            self.assertFalse(a[168:].any())
        self.assertEqual(fixed('P6').sum(),fixed('P7').sum())
        self.assertEqual(fixed('P2').sum(),fixed('P4').sum())
        self.assertEqual(len(TEST_DAYS),14)
        with self.assertRaises(ValueError): validate(np.full((182,10),10))
        a=fixed('P0');a[169,0]=1
        with self.assertRaises(ValueError): validate(a)
    def test_reward(self):
        delta=np.linspace(0,.1,10)
        for who in (-5,0,5):
            self.assertAlmostEqual(score(MEAN+delta,52,who)-score(MEAN,52,who),retained_gain(delta))
        self.assertAlmostEqual(retained_gain(delta,'S3'),.7*retained_gain(delta))
        self.assertEqual(gamma('S2')[4],1.)
    def test_shrink(self):
        _,beta=weights('sensitivity')
        self.assertEqual((beta<0).sum(),2)
        self.assertEqual(beta[TASKS.index('Wrist Flexion')],-.2446)
        for i in range(10):
            dy=SD*np.eye(10)[i]
            gain=score(MEAN+dy,52,weighting='sensitivity')-score(MEAN,52,weighting='sensitivity')
            self.assertAlmostEqual(gain,beta[i])
            self.assertAlmostEqual(gain,retained_gain(dy,weighting='sensitivity'))
    def test_dose(self):
        x,c=dose(np.zeros(10),MEAN,.2)
        self.assertFalse(x.any())
        x,c=dose(np.ones(10),MEAN,.2)
        np.testing.assert_allclose(x[~c],((MEAN+.2*x**.3)*60/P95)[~c],rtol=0,atol=1e-10)
        x,c=dose(np.full(10,60.),MEAN,.2)
        self.assertTrue(np.all(x<=2.073))
    def test_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);src=d/'export';src.mkdir()
            (src/'status.json').write_text(json.dumps({'state':'pilot','commit':'abc'}))
            assets=pack(src,d/'parts','results-check','abc',4096)
            self.assertTrue(len(assets)>2)
            restore(d/'parts',d/'out')
            self.assertEqual((src/'status.json').read_bytes(),(d/'out/status.json').read_bytes())
            assets[0].write_bytes(b'bad')
            with self.assertRaises(ValueError):restore(d/'parts',d/'corrupt')
            (src/'.env').write_text('fake')
            with self.assertRaises(ValueError):pack(src,d/'other','results-check','abc')
if __name__=='__main__':unittest.main()

