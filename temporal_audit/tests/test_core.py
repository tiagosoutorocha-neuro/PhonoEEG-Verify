import unittest
import numpy as np
from temporal_audit.core import audit_epoch,locate_exact,extract

class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(31031).normal(size=(3,1200))

    def test_clean(self):
        e=audit_epoch(self.x,extract(self.x,200,100),200)
        self.assertEqual((e.status,e.offset_samples),("agree",0))

    def test_one_sample(self):
        e=audit_epoch(self.x,extract(self.x,201,100),200)
        self.assertEqual((e.status,e.offset_samples),("shifted",1))

    def test_negative(self):
        e=audit_epoch(self.x,extract(self.x,190,100),200)
        self.assertEqual((e.status,e.offset_samples),("shifted",-10))

    def test_ambiguity(self):
        self.x[:,700:800]=self.x[:,200:300]
        e=audit_epoch(self.x,self.x[:,200:300].copy(),200)
        self.assertEqual(e.status,"ambiguous")
        self.assertIsNone(e.observed_start)

    def test_modified_signal(self):
        z=self.x[:,200:300].copy();z[1,4]+=0.0001
        self.assertEqual(audit_epoch(self.x,z,200).status,"unmatched")

    def test_boundaries(self):
        self.assertEqual(audit_epoch(self.x,self.x[:,200:300],200,[250]).status,"boundary_crossing")
        self.assertEqual(audit_epoch(self.x,self.x[:,200:300],200,[200,300]).status,"agree")
        self.assertEqual(locate_exact(self.x,self.x[:,200:300],[250]),[])

    def test_bounds(self):
        self.assertEqual(audit_epoch(self.x,self.x[:,200:300],-1).status,"out_of_range")
        self.assertEqual(audit_epoch(self.x,self.x[:,200:300],1150).status,"out_of_range")

    def test_no_implicit_unit_conversion(self):
        with self.assertRaises(ValueError):
            audit_epoch(self.x,self.x[:,200:300].astype("float32"),200)

    def test_exact_all_channels(self):
        z=self.x[:,200:300].copy();z[2,99]*=-1
        self.assertEqual(audit_epoch(self.x,z,200).status,"unmatched")

if __name__=="__main__":
    unittest.main()
