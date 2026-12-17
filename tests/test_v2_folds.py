import unittest
from p3.v2.grid import build
from p3.v2.folds import bind,jobs_for
class TestLocks(unittest.TestCase):
    def test_slots(self):
        settings={i:i for i in range(1,22)}
        valid={i:i!=14 for i in settings}
        grid=bind([None,5,6,8,10],[5,6],valid,settings)
        jobs=jobs_for(grid,build()['selection'])
        self.assertEqual(len(jobs),1514)
        for key,row in jobs.items():
            if row['access']=='development':
                for dep in row['dependencies']:
                    if dep=='selection':continue
                    self.assertEqual(jobs[dep]['access'],'development')
                    self.assertEqual(jobs[dep]['settings']['fold'],row['settings']['fold'])
            self.assertNotIn(key,row['dependencies'])
        self.assertEqual(jobs['f1-s1701-t5-fit']['status'],'excluded')
        self.assertEqual(jobs['f1-s1701-t0-updated']['status'],'excluded')
        self.assertEqual(jobs['f1-s1701-t0-frozen']['access'],'holdout')
        self.assertEqual(jobs['f1-s1701-free-ppo-sampled']['access'],'holdout')
        self.assertEqual(jobs['f0-s1701-library-ppo-fit']['access'],'development')
