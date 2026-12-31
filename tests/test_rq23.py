import unittest
import numpy as np
import pandas as pd
from manuscript.robustness import load, BASE, evaluate, metrics, verify_keys, expected_keys
from manuscript.refit import classify, EXTRA, csp_features
from phono.splits import splits

class RobustnessTests(unittest.TestCase):
    def setUp(self):
        b,v,t,y = np.indices((3,2,2,2)).reshape(4,-1)
        self.r = pd.DataFrame(dict(s=1,bloco=b+1,v=1+2*v,tom=t+1,
                                   target=y,idx_mat=np.arange(len(y))))
        self.df = expected_keys(self.r).assign(pred=y,score=y*1.0)

    def test_snapshot(self):
        by,sm = load()
        self.assertEqual(len(by),130)
        self.assertAlmostEqual(sm.loc[(sm.method==BASE)&(sm.metric=="BA"),"mean"].item(),.5190204678362573)

    def test_labels_and_auc(self):
        d=self.df.copy()
        d.score += 100*d.block
        z=metrics(d)
        self.assertEqual((z["sensitivity"],z["specificity"],z["AUC"],z["MCC"]),(1,1,1,1))
        z=metrics(d.assign(pred=1,score=0))
        self.assertEqual((z["sensitivity"],z["specificity"],z["AUC"],z["MCC"]),(1,0,.5,0))

    def test_duplicates_and_missing(self):
        for bad in (self.df.iloc[:-1],pd.concat([self.df.iloc[1:],self.df.iloc[[1]]])):
            with self.assertRaises(ValueError):
                verify_keys(bad,self.df)

    def test_fold_exclusion(self):
        for name,_,tr,te in splits(self.r,0,False,False):
            if name=="cross":
                for key in ("bloco","v"):
                    self.assertFalse(set(self.r[key].iloc[tr]) & set(self.r[key].iloc[te]))

    def test_train_only_and_coverage(self):
        r=self.r
        raw=np.random.default_rng(44).normal(size=(len(r),62,1100)).astype("float32")
        d=classify(r,raw)
        self.assertEqual(set(evaluate(d,r).method),set(EXTRA))
        altered=r.copy()
        altered.loc[altered.bloco==1,"target"]=1-altered.loc[altered.bloco==1,"target"]
        other=classify(altered,raw)
        np.testing.assert_allclose(d[d.block==1].score,other[other.block==1].score)
