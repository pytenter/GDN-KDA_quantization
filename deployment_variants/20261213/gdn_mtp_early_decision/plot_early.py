"""Generate vector PDF and high-resolution PNG figures from measured data."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from policy_early import GROUPS
from prepare import file_hash,read
from plan import write
from report_early import LABEL,maybe


PALETTE=("#2166ac","#b35806","#1b7837","#762a83","#4c4c4c","#b2182b")
SHORT={"fixed3":"Fixed 3","fixed4":"Fixed 4","fixed5":"Fixed 5","fixed6":"Fixed 6","fixed7":"Fixed 7",
       "hibana":"Hibana-style","svip":"SVIP eager","svip-opt":"SVIP graphs","dloop":"DLoop 3/6",
       "single":"Single decision","interval":"Fixed interval","uncertain":"Uncertainty gate",
       "utility":"Cost-aware gate","ar":"Ordinary decode"}


def figure(path,name,fig):
    fig.savefig(path/f"{name}.pdf",bbox_inches="tight",pad_inches=.055)
    fig.savefig(path/f"{name}.png",bbox_inches="tight",pad_inches=.055,dpi=360)
    plt.close(fig)


def axes(width=6.8,height=2.6):
    fig,ax=plt.subplots(1,2,figsize=(width,height),layout="constrained")
    for g,a in zip(GROUPS,ax,strict=True):
        a.set_title(LABEL[g])
        a.grid(axis="y",color="#e5e5e5",lw=.55)
        a.set_axisbelow(True)
    return fig,ax


def curves(path,info,scope):
    rows=[r for r in info["prediction"] if r["role"]==scope and r["family"]=="base"]
    if not rows:
        return
    for name,delta,title in (("01-observation-auroc",False,"AUROC"),("02-marginal-information",True,"BCE reduction")):
        fig,axs=axes()
        axs[0].sharey(axs[1])
        source=([r for r in info["marginal"] if r["role"]==scope and r["kind"]=="additional-observation"]
                    if delta else rows)
        for g,ax in zip(GROUPS,axs,strict=True):
            for j,col in zip(range(4,8),PALETTE,strict=False):
                cells=sorted((r for r in source if r["group"]==g and r["label"]==f"Y{j}"),key=lambda r:r["m"])
                cells=[(c["m"],c["metrics"]["bce" if delta else "auroc"]) for c in cells]
                cells=[(x,y) for x,y in cells if y["value"] is not None and y["ci95"][0] is not None]
                if not cells:
                    continue
                x=[a for a,_ in cells]
                y=[b["value"] for _,b in cells]
                lo,hi=np.array([b["ci95"] for _,b in cells]).T
                ax.plot(x,y,"o-",color=col,label=f"$Y_{j}$",lw=1.25,ms=3.0)
                ax.fill_between(x,lo,hi,color=col,alpha=.13,lw=0)
            ax.set_xlabel("Additional observed proposal" if delta else "Observed proposals")
            ax.set_ylabel(title)
            ax.set_xticks(range(int(delta),7))
            if delta:
                ax.axhline(0,color="#555555",lw=.75,ls="--")
        axs[1].legend(frameon=False,ncol=2)
        figure(path,name,fig)


def costs(path,over,info,policies,scope):
    if over:
        fig,axs=axes(height=2.75)
        for g,ax in zip(GROUPS,axs,strict=True):
            row=over[g]
            draw=row["gpu_and_cpu"]
            base=draw["Awall"]
            delta=lambda m,k:1000*(draw[m+k]-(base if k=="wall" else 0))
            marks=[("A","Full",0),("B","Eager",0),("C","Split",0),("D","Stats",0),("E","Predict",1),
                   ("F","Scalar",1),("G","Eager SVIP",4),("H","Device SVIP",4)]
            offsets=(8,16,-12,-3,5,10,6,-10)
            for j,(m,n,x) in enumerate(marks):
                ax.scatter(x,delta(m,"wall"),color=PALETTE[j%6],s=22,marker="o" if m not in "BG" else "s")
                ax.annotate(m,(x,delta(m,"wall")),xytext=(3,offsets[j]),textcoords="offset points",fontsize=7)
            ax.set_xlabel("Checks per forced round")
            ax.set_ylabel("Wall increment vs A (ms)")
            ax.set_xticks(range(5))
        figure(path,"03-decision-overheads",fig)
    v=policies.get(scope)
    if not v:
        return
    fig,axs=axes()
    rows=[r for r in info["prediction"] if r["role"]==scope and r["family"]=="F" and r["m"]<=3]
    for g,ax in zip(GROUPS,axs,strict=True):
        for m in (1,2,3):
            auc=[c["metrics"]["auroc"]["value"] for c in rows if c["group"]==g and c["m"]==m]
            if len(auc)!=4 or any(a is None for a in auc):
                continue
            decision=v[g]["methods"][f"S{m}"]
            cost=decision["overhead_ms"]
            x=np.mean(auc)
            y=decision["net"]
            ax.scatter(x,y,s=30+150*cost,color=PALETTE[m-1])
            ax.annotate(f"S{m}, {cost:.3f} ms",(x,y),xytext=(5,-5),textcoords="offset points",fontsize=7)
        ax.set_xlabel("Mean AUROC on Y4–Y7")
        ax.set_ylabel("Paired net throughput (tok/s)")
        ax.margins(x=.28,y=.16)
    figure(path,"04-prediction-cost-throughput",fig)


def trends(path,info,scope):
    if not info.get("trends"):
        return
    fig,axs=axes(height=2.95)
    for g,ax in zip(GROUPS,axs,strict=True):
        cases=info["trends"].get(scope+"/"+g,[])
        for i,r in enumerate(cases):
            if not r["matched"]:
                continue
            rows=[r["y"][f"Y{j}"] for j in range(4,8)]
            mid=np.array([cell["value"] for cell in rows])
            lower,upper=np.asarray([cell["ci95"] for cell in rows],dtype=float).T
            label=r["trend"].replace("-"," ") + f" ({r['matched']})"
            ax.errorbar(np.arange(4,8)+(i-2.5)*.035,mid,[(mid-lower).clip(0),(upper-mid).clip(0)],
                         marker="o",lw=1,ms=3,capsize=1.8,color=PALETTE[i],label=label)
        ax.set_xlabel("Candidate position")
        ax.set_ylabel("Probability of continuous acceptance")
        ax.set_xticks(range(4,8))
        ax.set_ylim(-.03,1.04)
    axs[1].legend(frameon=False,fontsize=7,ncol=2)
    figure(path,"05-confidence-trends",fig)


def difficulty(path,info):
    data=info.get("difficulty",{})
    if not data:
        return
    fig,axs=plt.subplots(2,2,figsize=(6.8,4.04),layout="constrained")
    for (g,v),axes2 in zip(data.items(),axs,strict=True):
        for (key,start,title),ax in zip([("observation",1,"Selected checkpoint"),("depth",3,"Oracle draft depth")],axes2,strict=True):
            matrix=np.asarray([r[key] for r in v["rows"]],float)
            raw=matrix.copy()
            matrix/=matrix.sum(1,keepdims=True).clip(1)
            c=ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues",aspect="auto")
            ax.set_xticks(range(matrix.shape[1]),range(start,start+matrix.shape[1]))
            ax.set_yticks(range(4),[f"Q{k}" for k in range(1,5)])
            for i,j in np.ndindex(matrix.shape):
                if raw[i].sum():
                    ax.text(j,i,f"{matrix[i,j]*100:.0f}",ha="center",va="center",fontsize=7,
                            color="white" if matrix[i,j]>.58 else "#222222")
            ax.set_title(f"{LABEL[g]} · {title}")
            ax.set_ylabel("First-draft confidence quartile")
    fig.colorbar(c,ax=axs.ravel().tolist(),shrink=.76,label="Within-quartile ratio")
    figure(path,"06-difficulty-and-depth",fig)


def timeline(path,root):
    source=root/"results"/"timeline"
    if not (source/"complete.json").exists():
        return
    material={}
    for r in sorted((source/"rounds").glob("*.json")):
        _,g,key,m,_=r.stem.split(":")
        if m in ("svip","dloop","single") and not key.startswith("warm-"):
            raw=read(r)
            if raw:
                material[g,m]=raw[0]
    switches={"seed":"Draft seed","draft_segment":"Draft segment","draft_eager":"Draft eager","feature":"Features",
              "predict":"Predictor","target_verify":"Target & commit","draft_extend":"Draft extension"}
    color=dict(zip(switches,("#777777","#2166ac","#4393c3","#b35806","#762a83","#1b7837","#b2182b"),strict=True))
    fig,axs=axes(height=2.9)
    methods=("svip","dloop","single")
    for g,ax in zip(GROUPS,axs,strict=True):
        for i,m in enumerate(methods):
            row=material.get((g,m))
            if not row:
                continue
            for cell in row["timeline"]:
                kind=cell["stage"]
                if kind not in switches:
                    continue
                a,b=cell["start_ms"],cell["end_ms"]
                ax.broken_barh([(a,b-a)],(i-.25,.5),facecolor=color[kind],lw=0)
        ax.set_yticks(range(len(methods)),[SHORT[m] for m in methods])
        ax.set_xlabel("GPU event interval (ms)")
    handles=[Patch(color=color[k],label=v) for k,v in switches.items()]
    fig.legend(handles=handles,bbox_to_anchor=(.5,-.025),loc="upper center",ncol=4,frameon=False,fontsize=7)
    figure(path,"07-actual-timeline",fig)


def online(path,query):
    data=query.get("table",{}).get("primary")
    if not data:
        return
    fig,axs=axes(height=3.7)
    drawn=False
    for g,ax in zip(GROUPS,axs,strict=True):
        options=[]
        for method,row in data[g]["methods"].items():
            item=row.get("paired",{}).get("fixed",{}).get("all",{})
            if item.get("pairs") and item["total_ratio_ci95"][0] is not None:
                options.append((method,item["total_ratio"],item["total_ratio_ci95"]))
        if not options:
            continue
        drawn=True
        labels,values,err=zip(*options)
        values=np.asarray(values)
        bounds=np.asarray(err)
        ax.errorbar((values-1)*100,np.arange(len(values)),
            xerr=np.abs(bounds.T-values)*100,fmt="o",capsize=2,ms=3.2,color=PALETTE[0])
        ax.set_yticks(range(len(labels)),[SHORT[m] for m in labels])
        ax.invert_yaxis()
        ax.axvline(0,ls="--",lw=.7,c="#444444")
        ax.set_xlabel("Same-prompt throughput gain (%)")
    if drawn:
        figure(path,"08-online-speedups",fig)
    else:
        plt.close(fig)
        for ext in ("pdf","png"):
            (path/f"08-online-speedups.{ext}").unlink(missing_ok=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--development",action="store_true")
    a=p.parse_args()
    root=a.run
    out=root/("development" if a.development else "analysis")
    path=out/"figures"
    path.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titlesize":9,"pdf.fonttype":42})
    info=read(out/"information.json")
    scope="development" if a.development else "test"
    off={"development":maybe(root/"fit"/"policy-oof.json")} if a.development else maybe(out/"offline-policy.json")
    curves(path,info,scope)
    costs(path,maybe(root/"fit"/"overhead.json"),info,off,scope)
    trends(path,info,scope)
    difficulty(path,info)
    timeline(path,root)
    online(path,maybe(out/"online-results.json"))
    found={p.name:file_hash(p) for p in sorted(path.iterdir()) if p.suffix in (".pdf",".png")}
    write(path/"manifest.json",dict(figures=found,complete=len(found)==16,scope=scope))


if __name__=="__main__":
    main()
