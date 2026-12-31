"""Ten manuscript figures from audited PhonoEEG-Verify derived inputs.

Deterministic. No fitting, no raw EEG, no selection of the best classifier.
Exports vector PDF + SVG and 600-dpi PNG. Python 3.12, numpy/pandas/matplotlib.
"""
from pathlib import Path
import argparse
from .snapshot import verify_snapshot
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import font_manager
import os
import warnings
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

# Use the actual installed Arial family when available, without bundling fonts.
# Liberation Sans is a metrically compatible fallback for reproducible Linux builds.
def configure_typography():
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        path = windows_fonts / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    families = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Liberation Sans", "DejaVu Sans")
                   if f in families), "DejaVu Sans")
    if family != "Arial":
        warnings.warn(f"Arial is not installed; using {family}.", RuntimeWarning)
    return family

FONT_FAMILY = configure_typography()
BLUE = "#286BA6"
ORANGE = "#C45920"
TEAL = "#137D73"
SLATE = "#6C7784"
INK = "#202C3B"
MUTED = "#5B5B5B"
GRID = "#DCE3EA"
PALE = "#F2F6FA"
WHITE = "#FFFFFF"
plt.rcParams.update({
    "font.family": FONT_FAMILY, "font.weight": "normal", "font.size": 9,
    "axes.labelsize": 9, "axes.labelweight": "normal",
    "axes.titlesize": 10, "axes.titleweight": "normal",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#595959", "axes.linewidth": .65,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "legend.fontsize": 8.5, "legend.frameon": False,
})
NAMES={"linear":"Linear SVM","rbf":"RBF SVM","logistic":"Logistic","lda":"LDA","forest":"Random forest"}
REG_NAMES={"G1":"G1","G2":"G2","G3":"G3","G4":"G4"}

class Data:
    def __init__(self,root):
        self.root=Path(root)
        verify_snapshot(self.root)
        self.info=self.j("study_info.json")
        self.v=self.csv("continuous_V1_summary.csv")
        self.by=self.csv("continuous_V1_by_subject.csv")
        self.dif=self.csv("continuous_V1_differences.csv").rename(columns={"Unnamed: 0":"contrast"})
        self.paired=self.csv("matched_correction.csv")
        self.pdif=self.csv("continuous_V1paired_differences.csv").rename(columns={"Unnamed: 0":"contrast"})
        self.subject=self.csv("audit_subjects.csv").sort_values("s")
        self.tail=self.j("continuous_V1_tail.json")
        if self.info["audited"] != 3393 or self.info["paired_bf"] != 764:
            raise ValueError("Unexpected MSEEG coverage")
        if self.tail["n"] != 10 or not np.isclose(self.tail["observed"],self.get("cross")["mean"]):
            raise ValueError("Focal estimate differs from permutation input")
    def csv(self,n):return pd.read_csv(self.root/n)
    def j(self,n):return json.loads((self.root/n).read_text())
    def get(self,reg,feat="OAS",model="linear",table=None):
        d=self.v if table is None else table
        x=d[(d.regime==reg)&(d.feature==feat)&(d.model==model)]
        if len(x)!=1:raise ValueError((reg,feat,model,len(x)))
        return x.iloc[0].to_dict()
    def contrast(self,name,paired=False):
        d=self.pdif if paired else self.dif
        x=d[d.contrast==name]
        if len(x)!=1:raise ValueError(name)
        return x.iloc[0].to_dict()
    def random_block(self):
        z=self.by.query("feature=='OAS' and model=='linear' and regime in ['random','block']").pivot(index="s",columns="regime",values="BA").dropna()
        a=(z.random-z.block).to_numpy()
        b=np.random.default_rng(31031).choice(a,(20000,len(a)),replace=True).mean(1)
        return dict(n=len(a),mean=float(a.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)))

def panel(ax,letter,title):
    # A single text artist: no separate letter, no leading spaces that SVG
    # viewers may collapse. The label travels with its title in every export.
    artist = ax.set_title(f"{letter}. {title}", loc="left", fontsize=10,
                          fontweight="bold", pad=10, color=INK)
    artist.set_gid(f"panel-{letter}")

def heading(fig,title,sub=None):
    fig.text(.035,.975,title,fontsize=13,fontweight="bold",va="top",color=INK)
    if sub:fig.text(.035,.975 - 18/(72*fig.get_figheight()),sub,fontsize=9,va="top",color=MUTED)

def footer(fig,s):
    fig.text(.035,.023,s,fontsize=8,color=MUTED,va="bottom")

def err(ax,x,y,lo,hi,c=BLUE,vertical=False,marker="o",ms=5.5,zorder=4):
    if vertical: ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt=marker,color=c,ms=ms,capsize=3,elinewidth=1.5,zorder=zorder)
    else: ax.errorbar(x,y,xerr=[[max(0,x-lo)],[max(0,hi-x)]],fmt=marker,color=c,ms=ms,capsize=3,elinewidth=1.5,zorder=zorder)

def forest(ax,items,*,difference=False,lim=None,label=True,number=True):
    # Each tuple: label, row with mean/lo/hi in proportions, colour.
    for j,(name,row,c) in enumerate(items):
        y=len(items)-1-j; x,lo,hi=[100*row[k] for k in ("mean","lo","hi")]
        err(ax,x,y,lo,hi,c)
        if number:
            ax.text(1.025,y,f"{x:+.1f}" if difference else f"{x:.1f}",transform=ax.get_yaxis_transform(),ha="left",va="center",fontsize=8.4,color=c,fontweight="bold",clip_on=False)
    ax.set_yticks(range(len(items)),[q[0] for q in reversed(items)] if label else [""]*len(items))
    ax.set_ylim(-.55,len(items)-.45)
    ax.axvline(0 if difference else 50,color=MUTED,ls=(0,(3,3)),lw=1,zorder=1)
    if lim:ax.set_xlim(*lim)
    ax.set_xlabel("Difference (percentage points)" if difference else "Balanced accuracy (%)")
    ax.grid(axis="x",color=GRID,lw=.6,zorder=0)
    for k in ["left","right","top"]:ax.spines[k].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=4)

FORMATS = ("pdf", "svg", "png")

def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    titles = [obj for ax in fig.axes for obj in ax.get_children()
              if str(obj.get_gid() or "").startswith("panel-")]
    bounds = [obj.get_window_extent(renderer) for obj in titles]
    for j, b in enumerate(bounds):
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or b.y1 > fig.bbox.height:
            raise RuntimeError(f"Panel title clipped in {name}: {titles[j].get_text()}")
        if any(b.overlaps(other) for other in bounds[j+1:]):
            raise RuntimeError(f"Overlapping panel titles in {name}")
    for ext in FORMATS:
        fig.savefig(out/f"{name}.{ext}",dpi=600 if ext=="png" else 300)
    plt.close(fig)

def box(ax,x,y,w,h,title,body,fc=PALE,ec="#98B1C7",title_color=INK,ts=10,bs=9):
    ax.add_patch(Rectangle((x,y), w,h, linewidth=.7, edgecolor=ec, facecolor=fc, clip_on=False))
    ax.text(x+.014,y+h-.025,title,fontsize=ts,fontweight="bold",va="top",color=title_color)
    ax.text(x+.014,y+h-.077,body,fontsize=bs,va="top",color=INK,linespacing=1.3)

def arrow(ax,x1,y1,x2,y2,color=MUTED):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=10,color=color,lw=.8,shrinkA=2,shrinkB=2))

def fig1(d,out):
    i=d.info
    fig,ax=plt.subplots(figsize=(8.6,5.5))
    heading(fig,"Study design","MSEEG v1 and external validation of the temporal audit")
    fig.subplots_adjust(left=.045,right=.965,bottom=.065,top=.875)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    box(ax,.005,.77,.29,.20,"1. Data",f"{i['participants']} participants; 62 channels\n500 Hz; {i['audited']:,} imagery epochs")
    box(ax,.355,.77,.29,.20,"2. Temporal audit",f"{i['concordant']:,} aligned epochs\n{i['divergent']:,} displaced epochs",fc="#FFF2E7",ec=ORANGE,title_color=ORANGE)
    box(ax,.705,.77,.29,.20,"3. Reconstruction",f"{i['raw_verified']:,} epochs verified twice\n{i['sentinels']} whole-record sentinels",fc="#EAF5F2",ec=TEAL,title_color=TEAL)
    arrow(ax,.295,.87,.355,.87);arrow(ax,.645,.87,.705,.87)
    arrow(ax,.85,.77,.85,.685)
    box(ax,.515,.48,.48,.20,"4. B/F decoding sample",f"{i['candidate_bf']} candidates; {i['paired_bf']} paired epochs\n{ i['paired_bf_reconstructed']} reconstructed; A/U vowel contexts",fc="#EAF1FB",ec=BLUE,title_color=BLUE)
    box(ax,.005,.48,.45,.20,"5. Decoding model","32 channels; 1 s; 1–30 Hz\nOAS covariance + linear SVM",fc="#EAF1FB",ec=BLUE,title_color=BLUE)
    arrow(ax,.515,.58,.455,.58)
    ax.plot([.23,.23],[.48,.40],c=MUTED,lw=.8)
    ax.plot([.12,.88],[.40,.40],c=MUTED,lw=.8)
    for q,(head,body) in enumerate([("RQ1. Integrity","Temporal offsets\nand reconstruction"),("RQ2. Transfer","Blocks, vowels\nand model choice"),("RQ3. Confounds","Metadata and\ntrial phases"),("RQ4. Context","New tones and\njoint transfer")]):
        x0=.005+q*.253
        arrow(ax,x0+.115,.40,x0+.115,.35)
        col,fill=[(ORANGE,"#FFF2E7"),(BLUE,"#EAF1FB"),("#7353A0","#F3EFF9"),(TEAL,"#EAF5F2")][q]
        box(ax,x0,.16,.23,.18,head,body,fc=fill,ec=col,title_color=col,ts=9.5,bs=8.8)
    ax.text(.005,.095,"RQ5. External validation of the audit",fontsize=9,fontweight="bold",va="top")
    ax.text(.005,.047,"Three speech EEG datasets. File integrity, injected faults, tool comparisons and decoding sensitivity.",fontsize=9,va="top")
    footer(fig,"MSEEG samples: 764 paired epochs for transfer and 714 common epochs for reconstruction. Decoding results are exploratory.")
    save(fig,out,"Fig01_study_design")

def fig2(d,out):
    fig=plt.figure(figsize=(8.8,6.0));heading(fig,"RQ1 | Temporal integrity and validation strategy","Concatenation offsets were systematic; correction did not reliably increase decoding accuracy.")
    gs=fig.add_gridspec(2,2,width_ratios=[1.02,1.25],height_ratios=[1,1.05],left=.10,right=.91,bottom=.19,top=.845,wspace=.62,hspace=.57)
    a=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1])
    panel(a,"A","Audited epochs by participant")
    s=d.subject
    y=np.arange(len(s))
    a.barh(y,s.concordant,color=TEAL,height=.65,label="Concordant")
    a.barh(y,s.shifted,left=s.concordant,color=ORANGE,height=.65,label="Shifted")
    a.set_yticks(y,[f"S{v}" for v in s.s]);a.invert_yaxis()
    for j,r in enumerate(s.itertuples()):
        if r.shifted:a.text(r.concordant+r.shifted/2,j,str(r.shifted),color=WHITE,ha="center",va="center",fontsize=8.5,fontweight="bold")
    a.set_xlabel("Exported epochs");a.set_xlim(0,365);a.xaxis.set_major_locator(MultipleLocator(100))
    a.grid(axis="x",color=GRID,lw=.6);a.set_axisbelow(True)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2,fontsize=8,handlelength=1.2,columnspacing=.8)
    panel(b,"B","Offsets after concatenation")
    ss=s.query("shifted>0")
    y=np.arange(len(ss));b.barh(y,ss.offset_minutes,color=ORANGE,height=.55)
    b.set_yticks(y,[f"S{v}" for v in ss.s]);b.invert_yaxis()
    for j,r in enumerate(ss.itertuples()):b.text(r.offset_minutes+1.1,j,f"{r.offset_minutes:.1f}",va="center",fontsize=8.2)
    b.set_xlim(0,76);b.set_xlabel("Temporal displacement (min)")
    b.grid(axis="x",color=GRID,lw=.6);b.set_axisbelow(True)
    panel(c,"C","Paired decoding contrasts")
    items=[("Corrected − original",d.contrast("OAS minus V0_common",True),TEAL),
           ("Random − block",d.random_block(),BLUE),
           ("Mixed − independent",d.contrast("OAS_linear_mixing"),BLUE)]
    forest(c,items,difference=True,lim=(-8,8))
    c.xaxis.set_major_locator(MultipleLocator(4))
    footer(fig,"A: 2,449 concordant + 944 shifted / 3,393 epochs. C: participant-bootstrap 95% CI; N = 10; matched correction uses 714 epochs.")
    save(fig,out,"Fig02_RQ1_temporal_integrity")

def fig3(d,out):
    fig=plt.figure(figsize=(8.8,6.75));heading(fig,"RQ2 | Consonant generalization","RQ2.1 holds out a block. RQ2.2 also holds out a vowel. Figure 7 reports paired model contrasts for RQ2.3.")
    gs=fig.add_gridspec(2,2,width_ratios=[1.02,1.19],height_ratios=[1.62,1],left=.18,right=.90,bottom=.20,top=.85,wspace=.55,hspace=.62)
    a=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1])
    panel(a,"A","Classifier benchmark")
    models=["linear","rbf","logistic","lda","forest"]
    keys=[(feat,m) for feat in ["OAS","PSD"] for m in models]
    arr=np.array([[d.get(reg,feat,m)["mean"]*100 for reg in ["block","cross"]] for feat,m in keys])
    cmap=LinearSegmentedColormap.from_list("balance",["#E9A98C","#FFFFFF","#569AC7"])
    im=a.imshow(arr,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(vmin=40,vcenter=50,vmax=60))
    a.set_xticks([0,1],["Novel block","Novel block\n+ vowel"])
    a.set_yticks(np.arange(10),[f"{feat} · {NAMES[m]}" for feat,m in keys])
    for y in range(10):
        for x in range(2):a.text(x,y,f"{arr[y,x]:.1f}",ha="center",va="center",fontsize=9,fontweight="bold" if (y,x)==(0,1) else "normal",color=INK)
    a.add_patch(plt.Rectangle((.5,-.5),1,1,fill=False,ec=BLUE,lw=1.2))
    a.axhline(4.5,color=GRID,lw=1.6)
    a.tick_params(length=0)
    a.set_xlabel("Balanced accuracy (%) | chance = 50%")
    for spine in a.spines.values():spine.set_visible(False)
    panel(b,"B","Primary result by participant")
    main=d.get("cross")
    ss=d.by.query("regime=='cross' and feature=='OAS' and model=='linear'").sort_values("s")
    y=np.arange(len(ss),0,-1)
    b.scatter(ss.BA*100,y,color=BLUE,s=27,zorder=3)
    err(b,100*main["mean"],0,100*main["lo"],100*main["hi"],BLUE,marker="D",ms=5.5)
    b.axvline(50,color=MUTED,ls="--",lw=1);b.set_xlim(30,72)
    b.set_yticks([*y,0],[*[f"S{s}" for s in ss.s],"Group"])
    b.set_ylim(-.6,10.6);b.grid(axis="x",color=GRID,lw=.6);b.tick_params(axis="y",length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("Balanced accuracy (%)")
    b.text(.0,-.25,f"Group: {main['mean']*100:.2f}% | p = {d.tail['p']:.4f} | N = {main['n']}",transform=b.transAxes,color=BLUE,fontsize=8.6,fontweight="normal")
    panel(c,"C","Vowel cost: matched training")
    # Those summary values and paired contrast computed on common targets.
    r1=d.get("same_equal");r2=d.get("cross_equal");delta=d.contrast("OAS_linear_vowel_cost")
    forest(c,[("Same vowel",r1,SLATE),("Novel vowel",r2,BLUE)],lim=(35,62))
    c.text(.0,-.36,f"Same − novel: {100*delta['mean']:+.2f} pp\n95% CI [{100*delta['lo']:+.2f}, {100*delta['hi']:+.2f}]",transform=c.transAxes,color=MUTED,fontsize=8.4,linespacing=1.3,va="top")
    footer(fig,"A: 10 pipelines; outlined cell is the focal model prioritized after pilot. B/C: 95% participant-bootstrap CI; no independent confirmation.")
    save(fig,out,"Fig03_RQ2_consonant_generalization")

def phase(ax,d,reg,letter,title):
    panel(ax,letter,title)
    names=["precue","listen","prepare","imagine"]
    for pref,col,mark,dx,lab in [("causal",BLUE,"o",-.065,"Causal filter"),("unfiltered",ORANGE,"s",.065,"No added filter")]:
        rr=[d.get(reg,pref+"_"+n) for n in names]
        xs=np.arange(4)+dx;ys=np.array([r["mean"]*100 for r in rr])
        ax.plot(xs,ys,color=col,marker=mark,ms=5.5,lw=1.85,label=lab,zorder=3)
        for xpos,y,r in zip(xs,ys,rr):err(ax,xpos,y,r["lo"]*100,r["hi"]*100,col,vertical=True,marker=mark,ms=4.4)
    ax.axhline(50,color=MUTED,lw=1,ls="--")
    ax.set_xticks(range(4),["Pre-cue","Listen","Prepare","Imagine"])
    ax.set_ylim(39,64);ax.set_ylabel("Balanced accuracy (%)")
    ax.grid(axis="y",color=GRID,lw=.6);ax.set_axisbelow(True)

def fig4(d,out):
    fig=plt.figure(figsize=(9.3,6.65));heading(fig,"RQ3 | Experimental confounds and timing","Metadata controls and equal-duration 400 ms windows; temporal transfer uses disjoint training blocks.")
    gs=fig.add_gridspec(2,2,left=.19,right=.91,bottom=.12,top=.85,wspace=.76,hspace=.62)
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,0]);e=fig.add_subplot(gs[1,1])
    panel(a,"A","Metadata vs EEG: block + vowel")
    features=[("Position","position",SLATE),("Categorical","categorical",SLATE),("Metadata","metadata",SLATE),("EEG","OAS",BLUE),("EEG + metadata","OAS+metadata",TEAL)]
    forest(a,[(lab,d.get("cross",feat),col) for lab,feat,col in features],lim=(39,58))
    delta=d.contrast("OAS+metadata minus metadata")
    a.text(.0,-.29,f"EEG increment: {100*delta['mean']:+.2f} pp [{100*delta['lo']:+.2f}, {100*delta['hi']:+.2f}]",transform=a.transAxes,fontsize=8.0,color=MUTED)
    phase(b,d,"block","B","Phase decoding: novel block")
    phase(c,d,"cross","C","Phase decoding: block + vowel")
    b.legend(loc="upper center",bbox_to_anchor=(.48,-.15),ncol=2,handlelength=1.5,columnspacing=.9,fontsize=8)
    panel(e,"D","Listen → imagine transfer")
    items=[("Block · causal",d.get("block","causal_listen_to_imagine"),BLUE),
       ("Block · no filter",d.get("block","unfiltered_listen_to_imagine"),ORANGE),
       ("Block + vowel\ncausal",d.get("cross","causal_listen_to_imagine"),BLUE),
       ("Block + vowel\nno filter",d.get("cross","unfiltered_listen_to_imagine"),ORANGE)]
    forest(e,items,lim=(42,59))
    footer(fig,"All panels: N = 10; participant-bootstrap 95% CI. 'No added filter' does not imply unprocessed acquisition data.")
    save(fig,out,"Fig04_RQ3_experimental_confounds")

def fig5(d,out):
    fig=plt.figure(figsize=(8.8,4.6));heading(fig,"RQ4 | Joint generalization to unseen contexts","All four conditions used a held-out block and equalized training on common target items.")
    gs=fig.add_gridspec(1,3,width_ratios=[1.13,1.05,1.48],left=.07,right=.90,bottom=.19,top=.795,wspace=.50)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1]);c=fig.add_subplot(gs[2])
    panel(a,"A","Held-out context")
    mats=np.array([[1,0,0],[1,1,0],[1,0,1],[1,1,1]])
    cmap=LinearSegmentedColormap.from_list("seen",["#EDF0F3","#96CEC8"])
    a.imshow(mats,aspect="auto",cmap=cmap,vmin=0,vmax=1)
    a.set_xticks([0,1,2],["Block","Vowel","Tone"])
    a.set_yticks(range(4),["G1","G2","G3","G4"])
    for y in range(4):
        for x in range(3):a.text(x,y,"Novel" if mats[y,x] else "Seen",ha="center",va="center",fontsize=8,fontweight="normal")
    for sp in a.spines.values():sp.set_visible(False)
    a.tick_params(length=0)
    panel(b,"B","Decoding")
    forest(b,[(g,d.get(g),BLUE if g!="G4" else TEAL) for g in ["G1","G2","G3","G4"]],lim=(39,60),label=False,number=False)
    for j,g in enumerate(["G1","G2","G3","G4"]):
        r=d.get(g);b.annotate(f"{100*r['mean']:.1f}",(100*r["mean"],3-j),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8.4,bbox=dict(fc="white",ec="none",pad=.5),color=TEAL if g=="G4" else BLUE)
    b.set_xticks([40,50,60])
    panel(c,"C","Cost of added restriction")
    forest(c,[(lab,d.contrast(k),TEAL) for lab,k in [("G1 − G3","G1-G3"),("G2 − G4","G2-G4"),("G1 − G4","G1-G4"),("G3 − G4","G3-G4")]],difference=True,lim=(-11,7))
    c.set_xticks([-10,-5,0,5])
    footer(fig,"N = 10; 764 unique test epochs across G1–G4. Error bars: participant-bootstrap 95% CI. No equivalence margin was specified.")
    save(fig,out,"Fig05_RQ4_tonal_generalization")

def fig6(d,out):
    from .consolidated import load_final, BASE
    _, sm, comparisons = load_final()
    metrics = sm.set_index(["method", "metric"])
    alpha_beta = metrics.loc[("Alpha + beta", "delta_BA")].to_dict()
    beta = metrics.loc[("13-30 Hz / linear SVM", "BA"), "mean"]
    n_contrasts = sm.query("metric=='delta_BA' and method != @BASE")
    n_zero = ((n_contrasts.lo <= 0) & (n_contrasts.hi >= 0)).sum()
    fig=plt.figure(figsize=(10.0,6.0))
    heading(fig,"Study synthesis | Integrity and phonological transfer",
            "MSEEG v1 shows systematic offsets. The paired results leave the effect on decoding uncertain.")
    gs=fig.add_gridspec(2,2,height_ratios=[2.4,1.05],width_ratios=[.92,1.32],
                        left=.10,right=.91,bottom=.12,top=.83,wspace=1.0,hspace=.53)
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,:])
    panel(a,"A","Reconstruction by participant")
    z=d.paired.sort_values("s")
    y=np.arange(len(z));change=z.difference.to_numpy()*100
    a.axvline(0,color=MUTED,lw=1,ls="--")
    a.hlines(y,0,change,color=SLATE,linewidth=1)
    a.scatter(change,y,color=np.where(change<0,ORANGE,TEAL),s=24,zorder=3)
    a.set_yticks(y,[f"S{s}" for s in z.s]);a.invert_yaxis()
    a.set_xlim(-23,23);a.set_xlabel("Reconstructed minus original (pp)")
    a.grid(axis="x",color=GRID,lw=.6)
    a.text(0,-.24,"714 matched epochs in 10 participants.",transform=a.transAxes,fontsize=8.5,color=MUTED)
    panel(b,"B","Key effects and uncertainty")
    cross=dict(d.get("cross"));g4=dict(d.get("G4"))
    for row in (cross,g4):
        for k in ("mean","lo","hi"):row[k]-=.5
    forest(b,[("Correction (RQ1)",d.contrast("OAS minus V0_common",True),TEAL),
              ("Block + vowel (RQ2.2)",cross,BLUE),
              ("Alpha + beta (RQ2.3)",alpha_beta,TEAL),
              ("EEG increment (RQ3)",d.contrast("OAS+metadata minus metadata"),TEAL),
              ("Joint transfer (RQ4)",g4,BLUE)],difference=True,lim=(-6.5,10))
    b.set_xticks([-5,0,5,10])
    b.text(0,-.24,"Blue shows distance from chance. Teal shows paired change.",transform=b.transAxes,fontsize=8.5,color=MUTED)
    c.set_xlim(0,1);c.set_ylim(0,1);c.axis("off")
    c.axhline(.98,color=GRID,lw=.9)
    c.text(.0,.865,"C. What the evidence supports",fontweight="bold",fontsize=10,color=INK,va="top")
    cards=[
        (0.0,.31,ORANGE,"27.82%","944 / 3,393 epochs displaced","All matched concatenation offsets."),
        (.34,.31,BLUE,f"{100*beta:.2f}%","Highest observed BA (beta)","22 models on the same 764 epochs."),
        (.68,.32,TEAL,f"{n_zero}/{len(n_contrasts)}","Paired intervals include zero","Model superiority remains unproven.")]
    for x,w,col,number,title,note in cards:
        c.plot([x,x+w],[.64,.64],color=col,lw=1.3)
        c.text(x,.55,number,fontsize=16,fontweight="bold",color=col,va="top")
        c.text(x,.28,title,fontsize=8.8,fontweight="bold",va="top")
        c.text(x,.145,note,fontsize=8.3,va="top",color=MUTED)
    from rq5plus.release import read
    st=read("cohorts").iloc[-1]
    cp=read("cp_summary").query("fs == 500 and split == 'session_position'").iloc[0]
    footer(fig,f"RQ5   Kara One, {st.n} IDs, {int(st.localized)}/{int(st.shifts)} exact shifts.   3M-CPSEED, {cp.changed}/{cp.n} predictions differed across clocks under position holdout. See Figs. 8–10.")
    save(fig,out,"Fig06_results_synthesis")

def robustness_plot(sm,out,name,title):
    labels = sm.method.drop_duplicates().tolist()
    data = sm.set_index(["method","metric"])
    n=len(labels)
    fig=plt.figure(figsize=(10.4, 2.35+.32*n))
    heading(fig,"RQ2.3 | " + title,"B/F classification on identical test epochs, with a new block and vowel for each participant")
    gs=fig.add_gridspec(1,3,left=.215,right=.97,top=.82,bottom=.185,wspace=.22,
                        width_ratios=(1,1.12,1))
    axes=[fig.add_subplot(gs[k]) for k in range(3)]
    for ax,letter,text in zip(axes,"ABC",["Balanced accuracy","Change from reference","Class-specific recall"]):
        panel(ax,letter,text)
        ax.set_ylim(-.55,n-.45)
        ax.set_yticks(range(n),labels[::-1] if ax==axes[0] else [""]*n)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.5)
        for j in range(n):
            if j%2==0:
                ax.axhspan(n-1.5-j,n-.5-j,color="#F2F6FA",zorder=-3,lw=0)
        ax.axvline(0 if ax==axes[1] else 50,color=SLATE,ls="--",lw=.8)
    for j,label in enumerate(labels):
        y=n-1-j
        for k,metric in enumerate(["BA","delta_BA"]):
            r=data.loc[(label,metric)]
            if j==0 and k==1:
                axes[k].text(0,y,"Reference",ha="center",va="center",fontsize=8,
                             bbox=dict(facecolor="#F2F6FA",edgecolor="none",pad=1))
            else:
                err(axes[k],100*r["mean"],y,100*r.lo,100*r.hi,
                    TEAL if k else BLUE,marker="D" if j==0 else "o",ms=4.8)
        f,b=[100*data.loc[(label,m),"mean"] for m in ("sensitivity","specificity")]
        axes[2].plot([f,b],[y,y],lw=1,color="#98A3AC")
        axes[2].scatter(f,y+.065,c=BLUE,marker="o",s=24,zorder=4,label="F" if j==0 else None)
        axes[2].scatter(b,y-.065,c=ORANGE,marker="s",s=19,zorder=4,label="B" if j==0 else None)
    for ax,lab in zip(axes,["Balanced accuracy (%)","Paired difference (pp)","Recall (%)"]):
        ax.set_xlabel(lab)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5,integer=True))
        ax.margins(x=.08)
    axes[2].legend(loc="upper right",bbox_to_anchor=(1.02,-.135),ncol=2,fontsize=8,
                   handletextpad=.15,columnspacing=.7,handlelength=1,borderaxespad=0)
    fig.text(.035,.074,"A and B show 95% participant-bootstrap intervals. F is the positive class. B recall is specificity.",fontsize=8.5)
    footer(fig,"Ten participants, 764 paired epochs. Exploratory comparisons with the broadband OAS / linear SVM reference. Intervals are unadjusted.")
    save(fig,out,name)

def fig7(d,out):
    from .consolidated import load_final, BASE
    _, sm, _ = load_final()
    m=sm.set_index(["method","metric"])
    groups = [
        ("Broadband covariance (OAS)", [
            (BASE,"Linear SVM (reference)"), ("OAS / RBF SVM","RBF SVM"),
            ("OAS / logistic","Logistic regression"), ("OAS / LDA","Shrinkage LDA"),
            ("OAS / random forest","Random forest")]),
        ("Welch spectral power (PSD)", [
            ("PSD / linear SVM","Linear SVM"), ("PSD / RBF SVM","RBF SVM"),
            ("PSD / logistic","Logistic regression"), ("PSD / LDA","Shrinkage LDA"),
            ("PSD / random forest","Random forest")]),
        ("Band-specific covariance · linear SVM", [
            ("4-8 Hz / linear SVM","Theta (4–8 Hz)"), ("8-13 Hz / linear SVM","Alpha (8–13 Hz)"),
            ("13-30 Hz / linear SVM","Beta (13–30 Hz)"), ("Theta + alpha","Theta + alpha"),
            ("Theta + beta","Theta + beta"), ("Alpha + beta","Alpha + beta"),
            ("Theta + alpha + beta","Theta + alpha + beta")]),
        ("Other representations", [
            ("FBCSP / LDA","Filter-bank CSP / LDA"), ("Log-Euclidean MDM","Log-Euclidean MDM"),
            ("Regional power","Regional power / logistic"), ("Imaginary coherency","Imag. coherency / logistic"),
            ("Power + coherency","Power + coherency / logistic")])]
    entries=[(name,label) for _,group in groups for name,label in group]
    if len(entries)!=22 or set(name for name,_ in entries)!=set(sm.method):
        raise ValueError("Figure and method inventory differ")
    fig=plt.figure(figsize=(11.0,9.25))
    heading(fig,"RQ2.3 | Robustness to representation and classifier",
            "22 configurations on 764 identical B/F test epochs; hold out both block and vowel within each of 10 participants.")
    gs=fig.add_gridspec(1,5,left=.035,right=.978,top=.875,bottom=.145,wspace=.085,
                         width_ratios=[2.45,2.05,2.0,1.85,1.16])
    labels,a,b,c,e=[fig.add_subplot(gs[0,k]) for k in range(5)]
    axes=(labels,a,b,c,e)
    pos=0; rows=[]; heads=[]
    for title, group in groups:
        heads.append((pos,title)); pos+=.84
        for method,label in group:
            rows.append((pos,method,label));pos+=1
        pos+=.30
    for ax in axes:
        ax.set_ylim(pos-.55,-.6);ax.set_yticks([])
        for sp in ("left","top","right"):ax.spines[sp].set_visible(False)
        ax.set_axisbelow(True)
        for y,method,_ in rows:
            if method==BASE:
                ax.axhspan(y-.44,y+.44,fc="#E9EDF2",ec="none",zorder=-2)
            elif method in {"8-13 Hz / linear SVM","13-30 Hz / linear SVM","Alpha + beta"}:
                ax.axhspan(y-.44,y+.44,fc="#E4F3EF",ec="none",zorder=-2)
        for y,_ in heads:
            ax.axhline(y+.40,c=GRID,lw=.7,zorder=0)
    labels.set_xlim(0,1);labels.axis("off")
    labels.text(0,1.015,"Feature / classifier",transform=labels.transAxes,
                fontsize=10,fontweight="bold",va="bottom")
    for y,t in heads:
        labels.text(.006,y,t,fontsize=9,fontweight="bold",color=INK,va="center")
    panel(a,"A","Balanced accuracy")
    panel(b,"B","Paired change")
    panel(c,"C","Class recall")
    panel(e,"D","Scores")
    a.set_xlim(40,68);a.set_xticks([40,45,50,55,60]);a.set_xlabel("Balanced accuracy (%)")
    b.set_xlim(-12,12);b.set_xticks([-10,-5,0,5,10]);b.set_xlabel("Difference (pp)")
    c.set_xlim(40,65);c.set_xticks([40,50,60]);c.set_xlabel("Recall (%)")
    for ax,chance in ((a,50),(b,0),(c,50)):
        ax.grid(axis="x",color=GRID,lw=.5)
        ax.axvline(chance,color=SLATE,ls="--",lw=.9,zorder=1)
    e.axis("off");e.set_xlim(0,1)
    e.text(.22,heads[0][0],"AUC",ha="center",va="center",fontsize=8.3,fontweight="bold")
    e.text(.78,heads[0][0],"MCC",ha="center",va="center",fontsize=8.3,fontweight="bold")
    for y,method,label in rows:
        ref=method==BASE
        special=method in {"8-13 Hz / linear SVM","13-30 Hz / linear SVM","Alpha + beta"}
        col=SLATE if ref else TEAL if special else BLUE
        labels.text(.047,y,label,va="center",fontsize=9,color=col if (ref or special) else INK,
                    fontweight="bold" if (ref or special) else "normal")
        v=m.loc[(method,"BA")]
        err(a,100*v["mean"],y,100*v.lo,100*v.hi,col,marker="D" if ref else "o",ms=4.3)
        a.text(67.6,y,f"{100*v['mean']:.2f}",ha="right",va="center",fontsize=8.4,
               color=col,fontweight="bold" if ref or special else "normal")
        v=m.loc[(method,"delta_BA")]
        if ref:
            b.text(0,y,"Reference",ha="center",va="center",fontsize=8,color=SLATE,
                   bbox=dict(fc="#E9EDF2",ec="none",pad=.8))
        else:
            err(b,100*v["mean"],y,100*v.lo,100*v.hi,TEAL if special else SLATE,ms=4.1)
        f,br=(100*m.loc[(method,k),"mean"] for k in ("sensitivity","specificity"))
        c.plot([f,br],[y,y],color="#A7ADB6",lw=.9)
        c.scatter(f,y-.10,c=BLUE,marker="o",s=21,zorder=4)
        c.scatter(br,y+.10,c=ORANGE,marker="s",s=18,zorder=4)
        e.text(.22,y,f"{m.loc[(method,'AUC'),'mean']:.3f}",ha="center",va="center",fontsize=8.4)
        e.text(.78,y,f"{m.loc[(method,'MCC'),'mean']:.3f}",ha="center",va="center",fontsize=8.4)
    # Legend sits below the axes, distinct from the axis labels.
    fig.text(.035,.091,"Gray row: reference. Green rows: alpha, beta and alpha + beta.",fontsize=8.6,color=MUTED)
    fig.text(.493,.091,"● F recall (sensitivity)",fontsize=8.6,color=BLUE)
    fig.text(.718,.091,"■ B recall (specificity)",fontsize=8.6,color=ORANGE)
    fig.text(.035,.063,"A, B: 95% participant-bootstrap intervals; all 21 paired intervals include zero. C, D: participant means.",
             fontsize=8.6,color=INK)
    footer(fig,"Exploratory, unadjusted comparisons. All models use the same participants and test epochs. AUC is estimated within outer folds; MCC uses pooled counts per participant.")
    save(fig,out,"Fig07_RQ2_3_robustness")

def fig8(d,out):
    from rq5plus.release import read,REFERENCE
    results=read("summary").set_index("dataset").loc[["3M-CPSEED","UGR-MINDVOICE","Kara One"]]
    log=pd.read_csv(REFERENCE/"recordings.csv")
    cp=log[log.dataset=="3M-CPSEED"]
    ug=pd.read_csv(REFERENCE/"ugr_trials.csv")
    ki=read("kara_lists").query("index == 'speaking_inds'")
    fig=plt.figure(figsize=(9.25,6.35))
    heading(fig,"RQ5 | Can the audit recover known timing errors?",
            "Controlled shifts and native event checks answer different questions.")
    def text(x,y,s,size=9,c=INK,bold=False,ha='left'):
        fig.text(x,y,s,fontsize=size,color=c,fontweight="bold" if bold else "normal",ha=ha,va="center")
    def rule(y):
        fig.add_artist(plt.Line2D([.035,.965],[y,y],color=GRID,lw=.85,transform=fig.transFigure))
    text(.035,.862,"A.   Evidence in the original files",10.5,INK,True)
    for j,(name,value,label,color) in enumerate([
            ("3M-CPSEED",f"{cp.sample_disagreement.sum():,} / {cp.events.sum():,}","event sample indices disagree\nwith onset × EDF sampling rate",ORANGE),
            ("UGR-MINDVOICE",f"{ug.valid.sum():,} / {ug.trials.sum():,}","syllable trials follow the expected\nsequence with consistent labels",TEAL),
            ("Kara One",f"{int(ki.backwards.gt(0).sum())} / {ki.participant.nunique()}","index files contain a backward\nstep in speaking_inds",ORANGE)]):
        x=.035+j*.322
        text(x,.802,name,9.4,INK,True)
        text(x,.740,value,16,color,True)
        text(x,.668,label,9)
    rule(.605)
    text(.035,.564,"B.   Controlled errors in eight-second signal excerpts",10.5,INK,True)
    text(.035,.513,"Dataset",8.6,MUTED,True)
    text(.231,.513,"IDs",8.6,MUTED,True,"right")
    for xpos,label in [(.319,"Faults found"),(.475,"Exact shifts"),(.621,"False alarms"),(.780,"Abstentions"),(.922,"All passed")]:
        text(xpos,.513,label,8.6,MUTED,True,'center')
    rule(.487)
    for i,((ds,row),n) in enumerate(zip(results.iterrows(),[20,15,14])):
        y=.451-i*.060
        text(.035,y,ds,9,INK,True)
        text(.231,y,f"{int(row.participants)}/{n}",8.8,MUTED,False,'right')
        for x,l,r in [(.319,'detected','faults'),(.475,'exact','displacements'),(.621,'false_alarms','intact'),
                     (.780,'abstained','duplicate'),(.922,'complete_pass','participants')]:
            text(x,y,f"{int(row[l])} / {int(row[r])}",9,TEAL if l=='exact' else INK,False,'center')
    rule(.298)
    text(.035,.263,"C.   How many injected faults did each check flag?",10.5,INK,True)
    total=int(results.faults.sum())
    for j,(name,key,col) in enumerate([("Count only","count_flags",SLATE),("Bounds only","range_flags",SLATE),
                                      ("Direct equality","equality_flags",BLUE),("Full audit","detected",TEAL)]):
        x=.035+j*.238
        hits=int(results[key].sum())
        text(x,.207,name,8.9,INK,True)
        text(x+.205,.207,f"{hits}/{total}",8.7,col,True,'right')
        for width,color in [(.205,GRID),(.205*hits/total,col)]:
            fig.add_artist(Rectangle((x,.162),width,.016,color=color,transform=fig.transFigure,lw=0))
    text(.035,.115,"Known shifts are a subset of faults. Duplicated windows require abstention. The last column counts participants with 30 correct decisions.",8.3)
    low=100*results.loc["Kara One","lo"]
    text(.035,.074,f"Kara One, exact 95% CI {low:.1f}–100%. Six repeat checks and eight additional IDs. The first two datasets informed development.",8.3)
    footer(fig,"Panel A reports file consistency. Panels B and C use injected errors. These tests do not measure speech decoding or physiological onset.")
    save(fig,out,"Fig08_RQ5_validation")

def fig9(d,out):
    from rq5plus.release import read
    means=read('methods')
    base=means.loc[means.suite=='basic'].set_index('method')
    hard=read('faults').query("method == 'PhonoEEG-Verify' and suite == 'stress'").set_index('kind')
    fig=plt.figure(figsize=(9.35,6.6))
    heading(fig,'RQ5 | What does source search add?',
            'Each method receives the same signal, extracted window, start and boundaries. All counts refer to controlled cases.')
    def txt(x,y,v,size=9,c=INK,b=False,align='left'):
        fig.text(x,y,v,fontsize=size,fontweight='bold' if b else 'normal',color=c,ha=align,va='center')
    def rule(y):fig.add_artist(plt.Line2D([.035,.965],[y,y],transform=fig.transFigure,lw=.8,color=GRID))
    def count(num,den):
        if pd.isna(num):return '—'
        return f'{int(num):,} / {int(den):,}'
    txt(.035,.862,'A. Basic benchmark on identical inputs',10.5,b=True)
    txt(.035,.803,'Workflow',8.7,MUTED,True)
    for x,v in zip([.408,.564,.728,.888],['Fault alerts','False alarms','Exact offsets','Abstentions']):
        txt(x,.803,v,8.7,MUTED,True,'center')
    rule(.78)
    for i,name in enumerate(['MNE + equality','Neo + equality','MNE + search','Neo + search','PhonoEEG-Verify']):
        z=base.loc[name]; y=.752-.042*i
        if i==4:fig.add_artist(Rectangle((.035,y-.019),.93,.038,color='#E4F3F0',zorder=-1,transform=fig.transFigure,lw=0))
        txt(.045,y,name,9,INK,i==4)
        for x,a,b in [(.408,'alerts','faults'),(.564,'false_alarms','intact'),(.728,'localized','locatable'),(.888,'abstained','duplicates')]:
            txt(x,y,count(z[a],z[b]),9,TEAL if i==4 else INK,i==4,'center')
    rule(.555)
    txt(.035,.520,'Equality uses library extraction with explicit checks. Search adds an independent source scan. A dash indicates an unrequested output.',8.4,MUTED)
    txt(.035,.453,'B. What happens when faults coincide?',10.5,b=True)
    for x,v in [(.035,'Perturbation'),(.437,'Core response'),(.738,'Cases'),(.892,'Offsets found')]:
        txt(x,.397,v,8.7,MUTED,True,'center' if x>.70 else 'left')
    rule(.374)
    blocks=[
        ('Drift, reset with drift or jump',['drift','reset_drift','hidden_jump'],'Unique shift',TEAL),
        ('Shift with a changed signal',['lost_sample','repeated_sample','channels','gain','rereference','filtered','nonfinite'],'No exact match',ORANGE),
        ('Shift across a declared break',['boundary_shift'],'Boundary conflict',ORANGE),
        ('Shift with a second copy',['duplicate_shift'],'Ambiguous source',BLUE),
        ('Same error in both clocks',['shared_clock'],'Apparent agreement',SLATE),
        ('Window shortened by one sample',['shorter'],'Apparent agreement',SLATE)]
    for i,(name,keys,status,color) in enumerate(blocks):
        r=hard.loc[keys];y=.342-i*.045
        txt(.035,y,name)
        txt(.437,y,status,9,color,True)
        txt(.738,y,f'{int(r.n.sum()):,}',9,INK,False,'center')
        txt(.892,y,count(r.known_offsets_recovered.sum(),r.shifted_inputs.sum()) if r.shifted_inputs.sum() else '—',9,INK,False,'center')
    rule(.09)
    footer(fig,'Shared timing errors require an independent marker. A declared duration lets the optional length check detect a shortened export.')
    save(fig,out,'Fig09_RQ5_tools')

def fig10(d,out):
    from rq5plus.release import read
    g=read('cp_subjects').query("fs==500 and split=='session_position'").sort_values('participant')
    q=read('cp_summary').query("fs==500").set_index('split')
    impact=read('probe_summary').query("participant=='MM20'").set_index('model')
    fig=plt.figure(figsize=(9.35,6.75))
    heading(fig,'RQ5 | How much does the choice of clock matter?',
            '3M-CPSEED used ten trial codes. Kara One used the first versus second interval in a pair.')
    a=fig.add_axes([.108,.216,.365,.606])
    panel(a,'A','3M-CPSEED by participant')
    y=np.arange(len(g))
    a.axvline(10,ls='--',lw=1,color=MUTED,zorder=2.2)
    a.hlines(y,g['sample'],g.onset,color='#A9B7C3',lw=1.25)
    a.scatter(g['sample'],y,s=33,c=ORANGE,marker='s',label='Sample index',zorder=3)
    a.scatter(g.onset,y,s=36,c=BLUE,edgecolor='white',linewidth=.6,label='Onset × rate',zorder=4)
    a.set_yticks(y,[s[-2:] for s in g.participant])
    a.set_ylim(len(g)-.45,-.55);a.set_xlim(0,max(20,g[['onset','sample']].max().max()+1))
    a.set_xlabel('Balanced accuracy (%)');a.set_ylabel('Participant ID')
    a.grid(axis='x',color=GRID,lw=.55)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.129),ncol=2,handletextpad=.3,columnspacing=.9)
    b=fig.add_axes([.66,.609,.278,.213])
    panel(b,'B','Onset minus sample index')
    b.axvline(0,ls='--',lw=1,color=MUTED)
    for i,(key,c) in enumerate([('session_position',TEAL),('session',BLUE)]):
        r=q.loc[key];err(b,r.delta,i,r.lo,r.hi,c)
    b.set_yticks([0,1],['Session +\nposition','Session'])
    b.set_ylim(-.68,1.68)
    lim=max(1.,np.ceil(q[['lo','hi']].abs().max().max()*2)/2+.2)
    b.set_xlim(-lim,lim);b.set_xlabel('Difference (percentage points)')
    b.grid(axis='x',color=GRID,lw=.55)
    c=fig.add_axes([.66,.216,.278,.213])
    panel(c,'C','MM20   Exposed minus purged')
    for i,name in enumerate(['Logistic','1-NN']):
        r=impact.loc[name]
        c.hlines(i,r.purged,r.unpurged,lw=1.4,color='#A9B7C3')
        c.scatter(r.unpurged,i,c=ORANGE,s=32,marker='s',label='Exposed' if i==0 else None,zorder=2)
        c.scatter(r.purged,i,c=TEAL,s=34,label='Purged' if i==0 else None,zorder=3)
        c.text(3,i,f'{r.delta:+.2f} pp',ha='left',va='center',fontsize=8.4,color=MUTED)
    c.set_yticks([0,1],['Logistic','1-NN']);c.set_ylim(-.7,1.7)
    c.set_xlim(0,102);c.set_xticks([0,25,50,75,100]);c.axvline(50,ls='--',lw=1,color=MUTED,zorder=0)
    c.set_xlabel('Interval-slot accuracy (balanced, %)')
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.36),ncol=2,handletextpad=.3,columnspacing=.8)
    r=q.loc['session_position']
    fig.text(.035,.062,f'A and B use {int(r.participants)} IDs at 500 Hz. With session and position held out, {int(r.changed):,} of {int(r.n):,} predictions changed. Bars show 95% participant intervals.',fontsize=8.4,color=MUTED)
    footer(fig,'C compares identical test rows with equal training counts per class. Dashed lines mark chance in A and C and zero difference in B.')
    save(fig,out,'Fig10_RQ5_decoding')

FIGURES=[fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8,fig9,fig10]

def generate(input_dir,out_dir):
    d=Data(input_dir);out=Path(out_dir)
    for f in FIGURES:
        if f in (fig6, fig7) and Path(input_dir).resolve()!=Path(__file__).resolve().parents[1]/"results/mseeg":
            from .snapshot import REFERENCE, digest
            if digest(Path(input_dir)/"continuous_V1_by_subject.csv")!=digest(REFERENCE/"continuous_V1_by_subject.csv"):
                raise ValueError("Rebuild RQ2.3 before combining different cohorts.")
        f(d,out)
    print(f"Generated {len(FIGURES)} figures in PDF, SVG and 600-dpi PNG: {out}")
    return d

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs",type=Path,default=root/"results/mseeg")
    ap.add_argument("--out",type=Path,default=root/"outputs/manuscript/figures")
    a=ap.parse_args();generate(a.inputs,a.out)
