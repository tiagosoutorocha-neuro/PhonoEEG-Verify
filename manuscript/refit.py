"""Optional, fixed RQ2.3 models on locally verified MSEEG signals."""
import os
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[key]="1"

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal.windows import dpss
from threadpoolctl import threadpool_limits
from phono.continuous import header, signal
from phono.decoding import CH32, cov, predict, prep, project, spectral
from phono.splits import splits
from phono.runtime import batch, Monitor, environment, dump
from .robustness import (BASE, RUN, ROOT, SUBJECTS, KEYS, digest, require, load,
                         expected_keys, evaluate, read_file, summarize, trials)

BANKS = {"Theta + alpha": (0,1), "Theta + beta": (0,2),
         "Alpha + beta": (1,2), "Theta + alpha + beta": (0,1,2)}
EXTRA = [BASE, *BANKS, "FBCSP / LDA", "Log-Euclidean MDM",
         "Regional power", "Imaginary coherency", "Power + coherency"]
LOCAL = ROOT / "outputs" / "rq23"
REGIONS = ["F3 F5 F7","F4 F6 F8","FC1 FC3 FC5","FC2 FC4 FC6",
           "C1 C3 C5","C2 C4 C6","FT7 T7 TP7","FT8 T8 TP8"]

def regional(sig):
    # Per trial only. Three DPSS tapers, 250 samples at 250 Hz.
    x = np.stack([sig[:,[CH32.index(c) for c in group.split()]].mean(1)
                  for group in REGIONS], axis=1)
    z = np.fft.rfft(x[:,:,None,:] * dpss(250,2,Kmax=3),axis=-1)
    power, edges = [], []
    for lo,hi in ((8,13),(13,31)):
        f = z[...,lo:hi].reshape(len(x),len(REGIONS),-1)
        spec = f @ f.conj().swapaxes(1,2) / f.shape[-1]
        diag = np.diagonal(spec.real,axis1=1,axis2=2)
        require(np.all(diag>0), "Zero regional power")
        power.append(np.log(diag))
        im = spec.imag / np.sqrt(diag[:,:,None]*diag[:,None,:])
        i,j = np.triu_indices(len(REGIONS),1)
        edges.append(im[:,i,j])
    return np.hstack(power),np.hstack(edges)

def csp_features(c, y, tr):
    # OAS-regularized covariance, two extreme filters per class and band.
    norm = c / np.trace(c,axis1=1,axis2=2)[:,None,None]
    a,b = (norm[tr[y[tr]==k]].mean(0) for k in (0,1))
    _,w = eigh(a,a+b)
    w = w[:,[0,1,-2,-1]]
    var = np.einsum("ik,nij,jk->nk",w,norm,w)
    return np.log(np.maximum(var/var.sum(1,keepdims=True),1e-15))

def classify(r,raw):
    y = r.target.to_numpy()
    sig = prep(raw)
    c = cov(sig)
    lc = spectral(c)
    banks = [cov(prep(raw,band=band)) for band in [(4,8),(8,13),(13,30)]]
    logs = [spectral(u) for u in banks]
    power,edges = regional(sig)
    records = []
    for tag,_,tr,te in splits(r,repeats=0,curves=False,tones=False):
        if tag!="cross":
            continue
        def store(name,pred,score):
            frame = expected_keys(r).iloc[te].copy()
            records.append(frame.assign(method=name,pred=pred,score=score))
        def fit(name,a,b,model="linear"):
            pred,score,_ = predict(a,b,y[tr],model)
            store(name,pred,score)
        fit(BASE,*project(c,lc,tr,te))
        coords = [project(u,l,tr,te) for u,l in zip(banks,logs)]
        for name,ix in BANKS.items():
            fit(name,*(np.hstack([coords[i][k] for i in ix]) for k in (0,1)))
        w = np.hstack([csp_features(u,y,tr) for u in banks])
        fit("FBCSP / LDA",w[tr],w[te],"lda")
        distances = [np.linalg.norm(lc[te]-lc[tr[y[tr]==k]].mean(0),axis=(1,2)) for k in (0,1)]
        margin = distances[0]-distances[1]
        store("Log-Euclidean MDM",(margin>0).astype(int),margin)
        for name,z in zip(EXTRA[-3:],(power,edges,np.hstack([power,edges]))):
            fit(name,z[tr],z[te],"logistic")
    return pd.concat(records,ignore_index=True)

def subject(task):
    s,run,out = task
    r = trials(run,s)
    x = signal(s, header(s))
    epochs = []
    for row in r.itertuples():
        segment = x[:,int(row.start0):int(row.end0)]
        require(segment.shape==(62,1100) and
                hashlib.sha256(segment.tobytes()).hexdigest()==row.corrected_sha,
                f"Incorrect signal window S{s} trial {row.idx_mat}")
        epochs.append(segment)
    with threadpool_limits(limits=1):
        df = classify(r,np.stack(epochs))
    old = read_file(run,s,"V1/predictions.csv.gz").query(
        "version=='V1' and fold_set=='base' and regime=='cross' and feature=='OAS' and model=='linear'")
    check = df[df.method==BASE].merge(old,on=KEYS,how="outer",validate="one_to_one")
    require(len(check)==len(r) and check.pred_x.eq(check.pred_y).all(),
            f"S{s} baseline changed. Review the inputs and software versions.")
    by = evaluate(df,r)
    require(set(by.method)==set(EXTRA), "Missing fitted method")
    df.to_csv(out/f"S{s}_predictions.csv.gz",index=False)
    by.to_csv(out/f"S{s}_metrics.csv",index=False)

def read_local(path):
    path = Path(path)
    info = json.loads((path/"complete.json").read_text())
    for f in ("by_subject.csv","summary.csv","RQ23_local.svg"):
        require(digest(path/f)==info["files"][f], "Changed local result")
    by = pd.read_csv(path/"by_subject.csv")
    require(set(by.method)==set(EXTRA), "Incomplete local methods")
    sm = summarize(by)
    pd.testing.assert_frame_equal(sm,pd.read_csv(path/"summary.csv"),rtol=1e-10,atol=1e-12)
    return sm

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,choices=[1,2,3,4],default=4)
    ap.add_argument("--run",type=Path,default=RUN)
    args = ap.parse_args()
    load()
    run = args.run.resolve()
    require((run/"S1/done.json").is_file(),f"Missing continuous run: {run}")
    out = LOCAL/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    env = environment()
    jobs = min(args.workers,env["physical"] or 2,max(1,int((env["logical"] or 2)*.8)))
    dump(out/"environment.json",dict(env=env,run=run.name,workers=jobs,
         modules={n:digest(Path(__file__).with_name(n)) for n in ["refit.py","robustness.py"]}))
    with Monitor(out/"resources.json"):
        batch(subject,[(s,run,out) for s in SUBJECTS],jobs,"rq23",margin=.8)
    by = pd.concat([pd.read_csv(out/f"S{s}_metrics.csv") for s in SUBJECTS],ignore_index=True)
    sm = summarize(by)
    by.to_csv(out/"by_subject.csv",index=False)
    sm.to_csv(out/"summary.csv",index=False)
    from .figures import robustness_plot
    robustness_plot(sm,out,"RQ23_local","Additional models on reconstructed signals")
    files = {p.name:digest(p) for p in out.iterdir() if p.is_file()}
    dump(out/"complete.json",dict(files=files))
    try:
        read_local(out)
    except Exception:
        (out/"complete.json").unlink(missing_ok=True)
        raise
    print("Completed local RQ2.3 run:",out)

if __name__=="__main__":
    main()
