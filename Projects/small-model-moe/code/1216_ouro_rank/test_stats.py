import json
import unittest
import numpy as np
from rankstats import effective_rank, summarize

class TestStats(unittest.TestCase):
    def test_spectrum(self):
        self.assertEqual(effective_rank([0.,0.]),0.)
        self.assertEqual(effective_rank([-1e-10,1]),1.)
        self.assertAlmostEqual(effective_rank([3]*5),5.)
        for x in ([-1e-8,1.], [np.inf], [[1]], []):
            self.assertRaises(ValueError,effective_rank,x)
    def test_threshold(self):
        s=summarize([512,128,256],[[.001,.001],[.01,.01],[.02,.02]])
        self.assertEqual((s['ranks'],s['minimum'],s['stable'],s['reversals'],s['left_censored'],s['ci']),
                         ([128,256,512],128,512,1,True,[512,512]))
        self.assertEqual(summarize([128],[[.02]])['ci'],[None,None])
        json.dumps(s,allow_nan=False)
        for r,x in (([4,4],[[1],[2]]),([0],[[0]]),([4],[1]),([4],[[np.nan]])):
            self.assertRaises(ValueError,summarize,r,x)
    def test_paired(self):
        x=np.array([[.03,-.02,.04],[-.02,.03,.04],[.00,.02,.003]])
        s=summarize([1,2,3],x,seed=37,draws=400)
        samples=[]
        for ids in np.random.default_rng(37).integers(0,3,size=(400,3)):
            last_fail=max([i+1 for i,v in enumerate(x[:,ids].mean(1)) if v>.01]+[0])
            samples.append(last_fail+1)
        self.assertEqual(s['miss_rate'],samples.count(4)/400)
        self.assertEqual(s['ci'],[v if v<4 else None for v in [sorted(samples)[i] for i in [9,389]]])

if __name__=='__main__':
    unittest.main()
