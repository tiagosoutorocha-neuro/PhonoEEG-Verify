"""MSEEG-specific adapter. Does not modify earlier outputs or raw input."""
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .core import audit_epoch, digest_array, extract
from .checksums import hash_file

SUBJECTS = (1,2,3,4,5,7,8,9,10,11)


def load_alignment(results):
    rows=[]
    for s in SUBJECTS:
        p=Path(results)/f"S{s}"
        done=json.loads((p/"done.json").read_text())["files"]
        f=p/"alignment.csv"
        if hash_file(f)!=done["alignment.csv"]:
            raise ValueError(f"alignment file hash mismatch: {s}")
        a=pd.read_csv(f)
        if set(a.s)!={s} or not a.idx_mat.is_unique:
            raise ValueError("subject/ID mismatch")
        rows.append(a)
    a=pd.concat(rows,ignore_index=True)
    if len(a)!=3393 or a.duplicated(["s","idx_mat"]).any():
        raise ValueError("unexpected inventory, not the full MSEEG v1 audited export")
    return a


def trace(results,out):
    a=load_alignment(results)
    ok=a.state.isin(["agree","recoverable"])
    if not ok.all():
        raise ValueError("unresolved alignments; stop and review")
    equations={
       "offset_equals_event_minus_urevent":a.imagina.isna()|a.urevent_imagina.isna()|a.delta.eq(a.imagina-a.urevent_imagina),
       "offset_equals_slice_difference":a.delta.eq(a.start0-a.original0),
       "event_is_matlab_1based":a.imagina.isna()|a.go0.eq(a.imagina-1),
       "original_slice_legacy_convention":a.urevent_imagina.isna()|a.original0.eq(a.urevent_imagina-100),
       "corrected_slice_legacy_convention":a.start0.eq(a.go0-99),
       "window_length_1100":a.end0.eq(a.start0+1100),
       "offset_ms_at_500hz":a.ms.eq(a.delta*2),
       "concordance_matches_hash_equality":a.state.eq("agree").eq(a.hash_mat.eq(a.corrected_sha)),
       "prior_independent_current_hash":a.hash_event.isna()|a.hash_event.eq(a.corrected_sha),
    }
    failed={k:int((~v).sum()) for k,v in equations.items()}
    if any(failed.values()):
        raise ValueError(f"trace inconsistency: {failed}")
    a["after_boundary"]=a.boundaries_before.gt(0)
    a["divergent"]=a.state.eq("recoverable")
    by=a.groupby(["s","boundaries_before","state"],as_index=False).agg(
          trials=("idx_mat","size"),offset_min=("delta","min"),offset_max=("delta","max"),
          event_min=("imagina","min"),urevent_min=("urevent_imagina","min"))
    by["offset_min_sec"]=by.offset_min/500
    by["offset_max_sec"]=by.offset_max/500
    table=pd.crosstab(a.after_boundary,a.divergent)
    tab={str(b):{str(d):int(table.loc[b,d]) if b in table.index and d in table.columns else 0
                 for d in (False,True)} for b in (False,True)}
    transitions=[]
    for s,g in a.groupby("s"):
        g=g.sort_values("go0")
        r=g.iloc[np.flatnonzero(np.r_[True,g.boundaries_before.to_numpy()[1:]!=g.boundaries_before.to_numpy()[:-1]])]
        transitions.extend(r[["s","idx_mat","bloco","pos","boundaries_before","imagina",
                               "urevent_imagina","delta","state"]].to_dict("records"))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    by.to_csv(out/"mseeg_boundary_offsets.csv",index=False)
    pd.DataFrame(transitions).to_csv(out/"mseeg_transitions.csv",index=False)
    affected=a[a.divergent]
    summary=dict(n=len(a),agree=int((~a.divergent).sum()),divergent=int(a.divergent.sum()),
                 affected_subjects=sorted(affected.s.unique().tolist()),
                 after_boundary_vs_divergent=tab,
                 exact_prior_current_hashes=int(a.hash_event.notna().sum()),
                 historic_event_coordinates_available=int((a.imagina.notna()&a.urevent_imagina.notna()).sum()),
                 failed_equations=failed,
                 offset_ranges_by_subject=affected.groupby("s").delta.agg(["min","max"]).reset_index().to_dict("records"),
                 scope="Verified exported alignment evidence, not a fresh reconstruction or proof of exact historical source script.")
    (out/"mseeg_trace_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def find_input(root, name):
    names=[name]
    if name=="code.zip":
        names.append("preprocessing code.zip")
    elif re.fullmatch(r"S\d+\.(set|fdt)",name):
        names.append(re.sub(r"^(S\d+)\.",r"\1-mono-0.5-70 ICA ALL.",name))
    elif name=="README.txt":
        pass
    for n in names:
        p=Path(root)/n
        if p.is_file():
            return p
    raise FileNotFoundError(Path(root)/name)


def verified_input(root,name,manifest):
    p=find_input(root,name)
    with p.open("rb") as f:
        md5=hashlib.file_digest(f,"md5").hexdigest()
    if md5!=manifest[name]:
        raise ValueError(f"publisher MD5 mismatch: {p}")
    return p


def inspect_source(data,out,manifest):
    zfile=verified_input(data,"code.zip",manifest)
    snippets=[]
    rx=re.compile(r"urevent|latency|EEG\s*\.\s*data|pop_mergeset|boundary|microvolt|\bµV\b|\buV\b",re.I)
    with zipfile.ZipFile(zfile) as z:
        for name in sorted(z.namelist()):
            if name.lower().endswith(".m"):
                raw=z.read(name)
                for lineno,line in enumerate(raw.decode("latin1").splitlines(),1):
                    if rx.search(line):
                        snippets.append(dict(file=name,sha256=hashlib.sha256(raw).hexdigest(),
                                             line=lineno,text=line.strip()))
    pd.DataFrame(snippets,columns=["file","sha256","line","text"]).to_csv(out/"matlab_source_evidence.csv",index=False)
    readme=verified_input(data,"README.txt",manifest)
    (out/"source_readme.txt").write_text(readme.read_bytes().decode("utf-8",errors="replace"),encoding="utf-8")
    return len(snippets)


def verify_subject(s,data,manifest,a):
    sp=verified_input(data,f"S{s}.set",manifest)
    fp=verified_input(data,f"S{s}.fdt",manifest)
    obj=loadmat(sp,simplify_cells=True,uint16_codec="latin1")
    f=obj.get("EEG",obj)
    fs=float(f["srate"]); nchan=int(f["nbchan"]); npoints=int(f["pnts"])
    if fs!=500 or nchan!=62 or fp.stat().st_size!=nchan*npoints*4:
        raise ValueError(f"S{s} header/data mismatch")
    raw=np.memmap(fp,dtype="<f4",mode="r",shape=(npoints,nchan)).T
    events=f["event"]; uevents=f["urevent"]
    bounds=[(i,float(e["latency"]),str(e.get("duration",""))) for i,e in enumerate(events)
             if str(e["type"]).strip().lower()=="boundary"]
    b=[int(np.floor(x[1])) for x in bounds]
    # Independent re-extraction from raw interleaved samples at two candidate coordinates.
    g=a[a.s==s].sort_values("go0")
    sentinels=set(g.idx_mat.iloc[[0,len(g)//2,-1]])
    affected=g[g.state=="recoverable"]
    if len(affected):sentinels.add(int(affected.idx_mat.iloc[0]))
    rows=[]
    for r in g.itertuples():
        event=events[int(r.event0)]
        pointer=int(event["urevent"])
        original=uevents[pointer-1]
        lat=float(event["latency"]); ulat=float(original["latency"])
        old=int(ulat)-100; new=int(lat)-100
        if not all([lat.is_integer(),ulat.is_integer(), pointer==int(r.urevent1),
                    str(event["type"])==str(original["type"]),int(event["type"])==int(r.code),
                    old==int(r.original0),new==int(r.start0)]):
            raise ValueError(f"S{s} pointer/latency/type mismatch: {r.idx_mat}")
        old_epoch=extract(raw,old,1100,b); new_epoch=extract(raw,new,1100,b)
        old_ok=digest_array(old_epoch)==r.hash_mat
        new_ok=digest_array(new_epoch)==r.corrected_sha
        if not (old_ok and new_ok):
            raise ValueError(f"S{s} exported evidence mismatch: {r.idx_mat}")
        sentinel="not_run"
        if r.idx_mat in sentinels:
            z=audit_epoch(raw,old_epoch,new,b)
            if z.status!=("agree" if old==new else "shifted") or z.observed_start!=old:
                raise ValueError(f"S{s} full-scan provenance not unique: {r.idx_mat}: {z.status}")
            sentinel=z.status
        prior_bounds=[v for v in bounds if v[1]<lat]
        rows.append(dict(s=s,idx_mat=r.idx_mat,original_hash_verified=old_ok,corrected_hash_verified=new_ok,
              event_latency=int(lat),urevent_latency=int(ulat),offset=int(lat-ulat),
              boundaries_before=len(prior_bounds),last_boundary_latency=prior_bounds[-1][1] if prior_bounds else None,
              offset_minus_floor_boundary=(int(lat-ulat)-int(np.floor(prior_bounds[-1][1]))) if prior_bounds else None,
              whole_record_sentinel=sentinel))
    units=[]
    for c in f.get("chanlocs",[]):
        units.append({k:str(c[k]) for k in c if k.lower() in ("labels","unit","units","physdim","physicaldimension")})
    unit_fields={str(k):str(v)[:400] for k,v in f.items() if "unit" in k.lower()}
    # Merely discovering a header field is not confirmation of physical calibration.
    header=dict(s=s,srate=fs,channels=nchan,points=npoints,boundaries=bounds,
                unit_fields=unit_fields,channel_units=units)
    return rows,header


def run_mseeg(data,results,out,workers=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest_path=Path(__file__).resolve().parents[1]/"phono"/"md5.txt"
    manifest=dict(line.split() for line in manifest_path.read_text().splitlines())
    a=load_alignment(results)
    n=inspect_source(data,out,manifest)
    rows=[];headers=[]
    with ThreadPoolExecutor(max_workers=min(2,max(1,workers))) as ex:
        for s,(r,h) in zip(SUBJECTS,ex.map(lambda s:verify_subject(s,data,manifest,a),SUBJECTS)):
            print(f"S{s} independently verified {len(r)} epochs",flush=True)
            rows.extend(r);headers.append(h)
    pd.DataFrame(rows).to_csv(out/"mseeg_independent_raw.csv",index=False)
    (out/"mseeg_headers.json").write_text(json.dumps(headers,indent=2),encoding="utf-8")
    summary=dict(verified_epochs=len(rows),matlab_snippets=n,
        checked_sentinels=sum(r["whole_record_sentinel"]!="not_run" for r in rows),
        unit_confirmed=False,unit_note="Inspect physical units, README and original acquisition/preprocessing provenance before enabling --unit-uv.")
    (out/"mseeg_raw_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary
