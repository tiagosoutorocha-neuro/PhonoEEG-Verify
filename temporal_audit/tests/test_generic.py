import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from temporal_audit.generic import run_generic

class GenericFixture(unittest.TestCase):
    def test_generic_file_interface(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            x=np.random.default_rng(11).normal(size=(4,1000))
            np.save(p/"signal.npy",x)
            np.save(p/"epochs.npy",np.stack([x[:,100:200],x[:,401:501]]))
            pd.DataFrame({"id":["a","b"],"epoch_index":[0,1],"expected_start":[100,400]}).to_csv(p/"events.csv",index=False)
            result=run_generic(p/"signal.npy",p/"epochs.npy",p/"events.csv",p/"out")
            self.assertEqual(result["states"],{"agree":1,"shifted":1})
