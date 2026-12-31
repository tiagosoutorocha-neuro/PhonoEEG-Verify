"""RQ2.3. Compare identical held-out trials, preserving participant and vowel weights."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from phono.analysis import stats
from phono.splits import paired
from .snapshot import ROOT, REFERENCE, SUBJECTS, digest, require, verify_snapshot

ARCHIVE = ROOT / "results" / "rq23"
RUN = ROOT / "outputs" / "continuous" / "0e52350bbf8d5025"
BASE = "OAS / linear SVM"
MODELS = {"linear": "linear SVM", "rbf": "RBF SVM", "logistic": "logistic",
          "lda": "LDA", "forest": "random forest"}
METHODS = {(f, m): f"{f} / {label}" for f in ("OAS", "PSD") for m, label in MODELS.items()}
METHODS.update({(band, "linear"): band.replace("Hz", " Hz") + " / linear SVM"
                for band in ("4-8Hz", "8-13Hz", "13-30Hz")})
KEYS = ["s", "idx_mat", "block", "v", "tone", "real"]
METRICS = ["BA", "sensitivity", "specificity", "AUC", "MCC", "delta_BA"]
COUNTS = ["TP", "FN", "TN", "FP"]

def read_file(run, s, rel):
    folder = Path(run) / f"S{s}"
    p = folder / rel
    expected = json.loads((folder / "done.json").read_text())["files"][rel]
    require(digest(p) == expected, f"Checkpoint mismatch in {p}")
    if rel == "alignment.csv":
        ref = json.loads((REFERENCE / "manifest.json").read_text())["inputs"]
        require(expected == ref[f"S{s}/alignment.csv"], "Different trial alignment")
    return pd.read_csv(p)

def trials(run, s):
    q = read_file(run, s, "alignment.csv")
    require(q.s.eq(s).all() and q.state.isin(["agree", "recoverable"]).all(),
            "Incomplete alignment")
    r = paired(q)
    require(r.corrected_sha.is_unique and r.idx_mat.is_unique, "Duplicate epochs")
    require(np.all(np.diff(np.sort(r.start0)) >= 1100), "Overlapping reconstructed epochs")
    return r

def expected_keys(r):
    return r.rename(columns={"bloco":"block", "tom":"tone", "target":"real"})[KEYS]

def verify_keys(df, ref):
    require(len(df) == len(ref) and not df.duplicated(["s", "idx_mat"]).any(),
            "Incomplete or repeated test IDs")
    require(df[KEYS].merge(ref[KEYS], on=KEYS, validate="one_to_one").shape[0] == len(ref),
            "Different test targets or labels")
    require(df.pred.isin([0,1]).all() and np.isfinite(df.score).all(), "Invalid predictions")

def metrics(g):
    """Equal vowels. AUC only compares scores from the same fitted classifier."""
    require(set(g.v) == {1,3} and g.real.isin([0,1]).all(), "Invalid classes or vowels")
    y, p = g.real.to_numpy(), g.pred.to_numpy()
    tp, fn, tn, fp = [int(((y==a)&(p==b)).sum()) for a,b in [(1,1),(1,0),(0,0),(0,1)]]
    recalls = g.assign(hit=y==p).groupby(["v","real"]).hit.mean().unstack()
    require(recalls.shape == (2,2) and recalls.notna().all().all(), "Missing vowel-class cell")
    spec, sens = recalls.mean().values
    auc = []
    for _, vowel in g.groupby("v"):
        values = []
        for _, fold in vowel.groupby("block"):
            positive = fold.real.to_numpy() == 1
            n = positive.sum()
            require(n > 0 and n * 2 == len(fold), "Unbalanced outer test fold")
            ranks = rankdata(fold.score.to_numpy())
            values.append((ranks[positive].sum() - n*(n+1)/2) / n**2)
        auc.append(np.average(values, weights=vowel.groupby("block").size()))
    den = np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return dict(BA=(sens+spec)/2, sensitivity=sens, specificity=spec, AUC=np.mean(auc),
                MCC=(tp*tn-fp*fn)/den if den else 0., TP=tp, FN=fn, TN=tn, FP=fp)

def evaluate(df, r):
    rows = []
    for label,g in df.groupby("method", sort=False):
        verify_keys(g, expected_keys(r))
        rows.append(dict(s=int(r.s.iloc[0]), method=label, epochs=len(g), **metrics(g)))
    data = pd.DataFrame(rows)
    data["delta_BA"] = data.BA - data.loc[data.method==BASE,"BA"].item()
    return data

def archived(run, s):
    r = trials(run,s)
    d = read_file(run,s,"V1/predictions.csv.gz")
    d = d.query("version=='V1' and fold_set=='base' and regime=='cross'").copy()
    d["method"] = [METHODS.get(k) for k in zip(d.feature, d.model)]
    d = d.dropna(subset=["method"])
    f = read_file(run,s,"V1/splits.csv.gz").query("set=='base' and regime=='cross'")
    require(set(f.fold)==set(d.fold) and f.fold.is_unique, "Unexpected fold list")
    for row in f.itertuples():
        tr,te = [set(map(int,x.split())) for x in (row.train_idx,row.test_idx)]
        held = r[r.idx_mat.isin(te)]
        require(held.bloco.nunique()==held.v.nunique()==1, "Mixed test context")
        b,v = held.bloco.iloc[0], held.v.iloc[0]
        require(tr == set(r.loc[(r.bloco!=b)&(r.v!=v),"idx_mat"]) and
                te == set(r.loc[(r.bloco==b)&(r.v==v),"idx_mat"]), "Outer split mismatch")
        fold = d[d.fold==row.fold]
        require(fold.ntrain.eq(len(tr)).all() and set(fold.idx_mat)==te, "Fold IDs mismatch")
    result = evaluate(d,r)
    require(set(result.method)==set(METHODS.values()), "Missing method")
    return result

def summarize(by):
    rows = []
    for label, g in by.groupby("method",sort=False):
        g = g.sort_values("s")
        require(tuple(g.s)==SUBJECTS and g.epochs.sum()==764, "Incomplete cohort")
        for key in METRICS:
            a = stats(g[key])
            rows.append(dict(method=label,metric=key,**{k:a[k] for k in ["mean","lo","hi"]}))
    return pd.DataFrame(rows)

def validate(by):
    verify_snapshot(REFERENCE)
    ref = pd.read_csv(REFERENCE/"continuous_V1_by_subject.csv").query("regime=='cross'")
    require(len(by)==130 and set(by.method)==set(METHODS.values()), "Invalid method inventory")
    require((by[COUNTS].sum(axis=1)==by.epochs).all(), "Confusion counts differ")
    for (f,m),label in METHODS.items():
        x = by[by.method==label].sort_values("s")
        y = ref[(ref.feature==f)&(ref.model==m)].sort_values("s")
        np.testing.assert_allclose(x.BA,y.BA,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(x.epochs,y.n_test)
    return summarize(by)

def load(folder=ARCHIVE):
    folder = Path(folder)
    h = json.loads((folder/"manifest.json").read_text())
    for name in ["by_subject.csv","summary.csv"]:
        require(digest(folder/name)==h["files"][name], "RQ2.3 checksum mismatch")
    by = pd.read_csv(folder/"by_subject.csv")
    summary = pd.read_csv(folder/"summary.csv")
    pd.testing.assert_frame_equal(validate(by),summary,atol=1e-12,rtol=1e-12)
    return by,summary

def build(run,out):
    by = pd.concat([archived(run,s) for s in SUBJECTS],ignore_index=True)
    summary = validate(by)
    out.mkdir(parents=True,exist_ok=False)
    for d,name in [(by,"by_subject.csv"),(summary,"summary.csv")]:
        d.to_csv(out/name,index=False,lineterminator="\n")
    paths = [f"S{s}/{name}" for s in SUBJECTS for name in
             ["alignment.csv","V1/splits.csv.gz","V1/predictions.csv.gz"]]
    meta = dict(run=run.name,inputs={k:digest(run/k) for k in paths},
                files={n:digest(out/n) for n in ("summary.csv","by_subject.csv")})
    (out/"manifest.json").write_text(json.dumps(meta,indent=2))
    load(out)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--rebuild",type=Path,help="New directory for archived prediction summaries")
    args=parser.parse_args()
    if args.rebuild:
        build(args.run,args.rebuild)
    by,sm=load(args.rebuild or ARCHIVE)
    print(sm.pivot(index="method",columns="metric",values="mean").round(5))
