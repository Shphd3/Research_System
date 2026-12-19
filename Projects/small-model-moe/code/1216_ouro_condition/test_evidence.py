import unittest, numpy as np
from evidence import score, paired
class Check(unittest.TestCase):
    def test_mixed(self):
        w=np.array([[[1,1,1,1],[1,1,1,1]], [[1,0,0,0],[0,.01,0,0]], [[0,0,0,1],[0,0,1,1]], [[1,0,0,0],[0,0,0,3]]])[:,None]
        s=score(w,[0,0,-1,1],[0,0,3,1])
        for name,arr in dict(picked=[-1,0,3,3],answer=[1,1,0,1],hit=[0,1,1,0],
                              joint=[0,1,0,0],mass=[1,.5,1,0],margin=[0,.495,.5,-1.5]).items():
            np.testing.assert_allclose(s[name],arr)
    def test_paired(self):
        rng=np.random.default_rng(331)
        r=paired([0,0,2,4],[1,1,1,1],[5,5,5,9],draws=128,seed=331)
        self.assertAlmostEqual(r['diff'],4/3)
        boot=[np.mean([[-1/3,3][i] for i in rng.integers(2,size=2)]) for _ in range(128)]
        np.testing.assert_allclose([r['lo'],r['hi']],np.percentile(boot,[2.5,97.5]))
        self.assertEqual(r['n_groups'],2)
    def test_invalid(self):
        x=np.ones((1,1,1,4))
        for a in [x*float('nan'),-x,x[:0],x[0]]:
            self.assertRaises(ValueError,score,a,[0],[0])
        for p,t in [([4],[0]),([0],[-1]),([1,2],[0]),([0],[4])]:
            self.assertRaises(ValueError,score,x,p,t)
        self.assertRaises(ValueError,paired,[1],[np.nan],[1])
if __name__=='__main__':unittest.main()
