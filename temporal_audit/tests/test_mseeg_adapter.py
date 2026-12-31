import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.io import savemat
from temporal_audit.core import digest_array
from temporal_audit.mseeg import verify_subject

class AdapterFixture(unittest.TestCase):
    def test_independent_reextraction_from_eeglab_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            x=np.random.default_rng(31031).normal(size=(62,6500)).astype("<f4")
            x.T.tofile(root/"S1.fdt")
            ev=[dict(type="123",latency=750.,urevent=1.,duration=0.),
                dict(type="boundary",latency=2500.5,urevent=0.,duration=0.),
                dict(type="124",latency=3500.,urevent=2.,duration=0.)]
            ue=[dict(type="123",latency=750.),dict(type="124",latency=1000.)]
            savemat(root/"S1.set",dict(EEG=dict(srate=500,nbchan=62,pnts=6500,event=ev,
                    urevent=ue,chanlocs=[dict(labels=f"C{i}",units="uV") for i in range(62)])))
            manifest={p.name:hashlib.md5(p.read_bytes()).hexdigest() for p in root.iterdir()}
            rows=[]
            for i,(event0,ptr,lat,ulat,code) in enumerate([(0,1,750,750,123),(2,2,3500,1000,124)]):
                old,new=ulat-100,lat-100
                rows.append(dict(s=1,idx_mat=i,event0=event0,urevent1=ptr,code=code,
                    original0=old,start0=new,go0=lat-1,state="agree" if old==new else "recoverable",
                    hash_mat=digest_array(x[:,old:old+1100]),corrected_sha=digest_array(x[:,new:new+1100])))
            out,header=verify_subject(1,root,manifest,pd.DataFrame(rows))
            self.assertEqual([r["whole_record_sentinel"] for r in out],["agree","shifted"])
            self.assertEqual(out[1]["offset"],2500)
            self.assertEqual(out[1]["last_boundary_latency"],2500.5)
            self.assertEqual(header["channels"],62)
