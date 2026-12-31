"""Reusable adapter: real continuous and epoch .npy arrays + independently referenced CSV."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .core import audit_epoch,evidence_dict
from .checksums import hash_file


def run_generic(signal_path,epochs_path,events_path,out,boundaries_path=None):
    signal=np.load(signal_path,mmap_mode="r",allow_pickle=False)
    epochs=np.load(epochs_path,mmap_mode="r",allow_pickle=False)
    events=pd.read_csv(events_path)
    if signal.ndim!=2 or epochs.ndim!=3 or signal.shape[0]!=epochs.shape[1]:
        raise ValueError("expected signal (channels,samples), epochs (trial,channels,samples)")
    if signal.dtype!=epochs.dtype:
        raise ValueError("candidate and source must use the same data type and numerical scale")
    if not {"id","epoch_index","expected_start"}.issubset(events.columns):
        raise ValueError("CSV must include id, epoch_index, expected_start")
    if events.id.isna().any() or events.id.duplicated().any() or events.epoch_index.duplicated().any():
        raise ValueError("missing/duplicate identifiers")
    for key in ("epoch_index","expected_start"):
        v=pd.to_numeric(events[key],errors="raise").to_numpy()
        if not np.isfinite(v).all() or not np.equal(v,np.floor(v)).all():
            raise ValueError(f"noninteger {key}")
        events[key]=v.astype(np.int64)
    if set(events.epoch_index)!=set(range(len(epochs))):
        raise ValueError("events must cover every candidate epoch exactly once")
    bounds=[]
    if boundaries_path:
        b=pd.read_csv(boundaries_path)
        v=pd.to_numeric(b["boundary_sample"],errors="raise").to_numpy()
        if not np.isfinite(v).all() or not np.equal(v,np.floor(v)).all() or (v<0).any() or (v>signal.shape[1]).any():
            raise ValueError("invalid boundary_sample")
        bounds=sorted(set(v.astype(int).tolist()))
    rows=[]
    for r in events.itertuples():
        z=audit_epoch(signal,epochs[r.epoch_index],int(r.expected_start),bounds)
        rows.append(dict(id=r.id,epoch_index=r.epoch_index,**evidence_dict(z)))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows);d.to_csv(out/"generic_audit.csv",index=False)
    paths=[signal_path,epochs_path,events_path]+([boundaries_path] if boundaries_path else [])
    summary=dict(n=len(d),states=d.status.value_counts().to_dict(),
        input_hashes={str(p):hash_file(p) for p in paths},
        reference_note="expected_start must come from independently validated event coordinates. Exact equality only; no automatic correction.")
    (out/"generic_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary
