import unittest
import numpy as np
from src.data import load_data,split,FEATURES,CLINICAL
from src.methods import km,logrank,CoxPH,aft,step
from src.metrics import cindex
from src.forest import SurvivalForest
from src.neural import NeuralCox
class Tests(unittest.TestCase):
    def test_data_split(self):
        d=load_data();a,b=split(d);self.assertEqual(d.shape,(299,13));self.assertEqual(int(d.DEATH_EVENT.sum()),96);self.assertEqual((len(a),len(b)),(224,75));self.assertEqual(int(b.DEATH_EVENT.sum()),24);self.assertFalse(set(a.index)&set(b.index));self.assertFalse({"time","DEATH_EVENT"}&set(FEATURES))
    def test_km_simple(self):
        k=km([1,2,3],[1,0,1]);np.testing.assert_allclose(k[:,1],[2/3,2/3,0])
    def test_logrank_reference(self):
        d=load_data();self.assertAlmostEqual(logrank(d.time,d.DEATH_EVENT,d.diabetes)[1],.8404519854,places=7)
    def test_cindex(self):
        self.assertEqual(cindex([1,2,3],[1,1,1],[3,2,1]),1.)
        self.assertEqual(cindex([1,2,3],[1,1,1],[1,2,3]),0.)
    def test_cox_reference(self):
        d=load_data();m=CoxPH().fit(d[CLINICAL],d.time,d.DEATH_EVENT);self.assertAlmostEqual(np.exp(m.coef[0]),1.04496,places=4)
        s=m.survival(d[CLINICAL].iloc[:3],[0,30,90,240]);self.assertTrue(np.all(np.diff(s,axis=1)<=0));self.assertTrue(np.all(s[:,0]==1))
    def test_aft_reference(self):
        d=load_data();m=aft(d[CLINICAL],d.time,d.DEATH_EVENT,False);self.assertAlmostEqual(m["aic"],1277.883,places=2)
    def test_models(self):
        d=load_data();a,b=split(d)
        for m in [SurvivalForest(n_estimators=3,max_depth=2),NeuralCox()]:
            m.fit(a[FEATURES],a.time,a.DEATH_EVENT);s=m.survival(b[FEATURES].iloc[:3],[0,30,90,240])
            self.assertTrue(np.all(np.isfinite(s)) and np.all(np.diff(s,axis=1)<=1e-9) and np.all((s>=0)&(s<=1)))
if __name__=="__main__":unittest.main()
