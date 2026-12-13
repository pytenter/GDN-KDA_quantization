"""Draw the six motivation figures from validated measurements."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import GROUPS, band, grouped_weights
from dataset import load
from prepare import read


COLORS = ("#215685","#d96a49")
STEMS = ("fixed_depth","within_prompt","state_bins","gdn_layers","oracle_gap","feature_ablation")


def export(out,num,fig):
    for kind in ("pdf","png"):
        fig.savefig(out/f"fig{num}_{STEMS[num-1]}.{kind}",dpi=300,bbox_inches="tight")
    plt.close(fig)


def make(root,out):
    result = read(root/"analysis-dense"/"analysis.json")
    primary = [r for r in result["replay"] if r["role"]=="development"]
    meta,d = load(root,"dense")
    groups = np.array([r["group"] for r in meta])
    prompts = np.array([r["key"] for r in meta])
    mask = np.array([r["role"]=="development" and not r["region"].startswith("edge")
                       and r["stable"] and all(r["nested"]) for r in meta])
    pos = np.array([r["position"] for r in meta])
    plt.rcParams.update({
        "font.size":9,"axes.spines.top":False,"axes.spines.right":False,
        "axes.labelsize":9,"savefig.facecolor":"white","pdf.fonttype":42,
    })
    out.mkdir(exist_ok=True)
    # 1. Fixed-depth worker throughput on the same prefix set.
    fig,ax = plt.subplots(figsize=(4.8,3.0))
    for g,c in zip(GROUPS,COLORS):
        v = [next(r["tok_s"] for r in primary if r["group"]==g and r["method"]==f"Fixed k={k}")
             for k in range(3,8)]
        ax.plot(range(3,8),v,color=c,marker="o",label=g[5:]+"K")
    ax.set(xlabel="Proposed draft tokens",ylabel="Committed tokens / s",xticks=range(3,8))
    ax.legend(frameon=False)
    export(out,1,fig)

    # 2. Seeded ID order, one prompt from each quartile of output length.
    with (root/"analysis-dense"/"decisions.csv").open() as stream:
        decisions = {r["prefix_hash"]:int(r["k"]) for r in csv.DictReader(stream)
                     if r["method"]=="Per-round Oracle"}
    ids = []
    fig,axs = plt.subplots(2,4,figsize=(9.6,3.9),sharey=True)
    for g,color,row in zip(GROUPS,COLORS,axs):
        length = {key:read(root/"results/dense"/"receipts"/f"{key}.json")["output_tokens"]
                  for key in np.unique(prompts[mask & (groups==g)])}
        order = sorted(length,key=lambda k:length[k])
        for q,(group,ax) in enumerate(zip(np.array_split(order,4),row),1):
            key = min(group,key=lambda k:sha256(("fig2-v1:"+k).encode()).digest())
            select = mask & (prompts==key)
            points = [x["prefix_hash"] for i,x in enumerate(meta) if select[i]]
            ys = [decisions[id] for id in points]
            ax.scatter(100*pos[select]/length[key],ys,s=9,color=color)
            ax.set(title=f"{g[5:]}K · length Q{q}",xticks=[0,50,100],yticks=range(3,8))
            ids.append(dict(group=g,quartile=q,key=str(key),output_tokens=length[key]))
    fig.supxlabel("Generated position (% of canonical output)")
    fig.supylabel("Per-round oracle depth")
    fig.tight_layout()
    export(out,2,fig)
    from plan import write
    write(out/"fig2_prompts.json",ids)

    # 3. Causal state-change features with prompt-cluster intervals.
    fig,axs = plt.subplots(1,2,figsize=(8,2.8),sharey=True)
    rel = d["exact"][...,3].mean(axis=(1,2))
    records = []
    for g,ax in zip(GROUPS,axs):
        take = mask & (groups==g)
        x,y = rel[take],d["y"][take]
        weights = grouped_weights(prompts[take])
        bins = np.digitize(x,np.quantile(x,[.2,.4,.6,.8]))
        for j in (5,6,7):
            av,low,high = [],[],[]
            for q in range(5):
                selected = bins==q
                den = weights[:,selected].sum(axis=1)
                replicas = np.divide(weights[:,selected]@y[selected,j-1],den,
                                     out=np.full(len(weights),np.nan),where=den>0)
                lo,hi=band(replicas)
                av.append(y[selected,j-1].mean())
                low.append(lo)
                high.append(hi)
                records.append(dict(group=g,j=j,quantile=q+1,n=int(selected.sum()),p=float(av[-1]),lo=lo,hi=hi))
            ax.plot(range(1,6),av,marker="o",label=f"Y{j}")
            ax.fill_between(range(1,6),low,high,alpha=.16)
        ax.set(title=g[5:]+"K",xlabel="Relative GDN update quantile",xticks=range(1,6))
    axs[0].set_ylabel("Probability of extra commit")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    export(out,3,fig)
    write(out/"fig3_bins.json",records)

    # 4. Each layer was trained inside each prompt fold.
    with (root/"analysis-dense"/"layers.csv").open() as stream:
        layers = [r for r in csv.DictReader(stream) if r["role"]=="development" and r["layer"].isdigit()]
    values = [float(r["auroc"]) for r in layers]
    scale_low = min(.5,np.floor(20*min(values))/20)
    scale_high = np.ceil(20*max(values))/20
    fig,axs = plt.subplots(2,1,figsize=(8.7,3.6),sharex=True)
    for g,ax in zip(GROUPS,axs):
        lookup = {(int(r["layer"]),int(r["j"])):float(r["auroc"]) for r in layers if r["group"]==g}
        im = ax.imshow([[lookup[l,j] for l in range(24)] for j in (5,6,7)],
                       aspect="auto",vmin=scale_low,vmax=scale_high,cmap="YlGnBu")
        ax.set(yticks=[0,1,2],yticklabels=["Y5","Y6","Y7"],title=g[5:]+"K")
    axs[1].set(xlabel="GDN layer (packed order)",xticks=range(0,24,2))
    fig.colorbar(im,ax=axs,label="Grouped-CV AUROC",fraction=.035)
    export(out,4,fig)

    # 5. Full-cohort replay speed relative to fixed k=5.
    names = {
        "Fixed k=5":"Fixed 5","Hibana-style EMA":"Hibana EMA","EMA+实测成本":"EMA / measured costs",
        "SVIP-style":"SVIP","AMTP-style":"AMTP adaptation","CurveK-style":"CurveK",
        "轮前 常规":"Pre / conventional","轮前 常规+GDN":"Pre / + GDN",
        "轮内 常规":"Intra / conventional","轮内 常规+GDN":"Intra / + GDN",
        "Per-request Oracle":"Request oracle","Per-round Oracle":"Round oracle",
    }
    diag = {(r["group"],r["method"]):r for r in primary}
    fig,ax = plt.subplots(figsize=(7.1,5.2))
    locations = np.arange(len(names))
    for j,(g,c) in enumerate(zip(GROUPS,COLORS)):
        series = [diag[g,k] for k in names]
        val = np.array([r["vs_fixed5"] for r in series])
        err = np.maximum(0,[val-[r["lo"] for r in series],[r["hi"] for r in series]-val])
        ax.barh(locations+(j-.5)*.36,val,color=c,height=.34,label=g[5:]+"K",
                xerr=err,error_kw=dict(lw=.75,capsize=2))
    ax.axvline(0,lw=.8,color="#333333")
    ax.set(yticks=locations,yticklabels=list(names.values()),
           xlabel="Change from fixed k=5 (%)")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="upper right")
    fig.tight_layout()
    export(out,5,fig)

    # 6. Incremental information at each decision time, paired by prompt.
    fig,axs = plt.subplots(2,2,figsize=(8.0,5.6),sharey=True,sharex=True)
    panels = (("常规+GDN","Gate and update records"),("常规+GDN同环四层","Four-layer ring"),
              ("常规+GDN完整","Full logical states"),("常规+Attention","Full-attention control"))
    for dec,ax in zip(("pre","intra"),axs):
        for g,a in zip(GROUPS,ax):
            for i,(added,label) in enumerate(panels):
                rows = [r for r in result["incremental"] if r["role"]=="development" and r["group"]==g
                        and r["decision"]==dec and r["before"]=="常规" and r["after"]==added]
                x = np.array([r["j"] for r in rows])+(i-1.5)*.15
                y = np.array([r["delta"] for r in rows])
                bounds = np.maximum(0,np.array([y-[r["lo"] for r in rows],[r["hi"] for r in rows]-y]))
                a.errorbar(x,y,yerr=bounds,fmt=("o","s","^","D")[i],capsize=2,
                           markersize=3,color=("#215685","#4f9a8b","#6f5d9c","#7c7c7c")[i],label=label)
            a.axhline(0,color="#333333",lw=.8)
            name="Pre-draft" if dec=="pre" else "Intra-draft"
            a.set(title=f"{g[5:]}K · {name}",xticks=range(4,8))
    fig.supylabel("Change in AUROC")
    fig.supxlabel("Additional draft position")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,
               bbox_to_anchor=(.5,-.08))
    fig.tight_layout()
    export(out,6,fig)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    make(a.root,a.root/"figures")
