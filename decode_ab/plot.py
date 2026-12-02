"""Plot paired decode speed changes for the main H8, mixed and SR controls."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


FEATURES = {
    "shared_qk":"Share Q/K across blocks", "shared_group":"Share within two tiles",
    "fwht":"Seven-stage Hadamard", "fwht_guarded":"Checked Hadamard",
    "fwht_sparse":"Checked Hadamard, selected lanes", "packed":"Contiguous FP16/INT8 access",
    "fold_input":"Reorder input weights", "fold_full":"Reorder input and output weights"}
EXAMPLES = {"gdn":{"H8","H_col_16","H_row_c_16","DAMP16"},
            "kda":{"H8","H_row_r_16","H_G32_8","H_G32_16","SR_G32_8","DAMP16"}}


def main(path):
    rows=json.loads((path/"summary.json").read_bytes())
    panels=[]
    for model,labels in EXAMPLES.items():
        eligible=[r for r in rows if r["model"]==model and r["config"] in labels and r["short_pairs"]]
        keep=[r for r in eligible if (r["feature"] in ("shared_qk","shared_group","fwht","fwht_guarded","fwht_sparse") and r["config"]=="H8")
              or r["feature"]=="fwht_guarded" and r["config"]=="H_G32_8"
              or r["feature"]=="packed" or r["feature"] in ("fold_input","fold_full") and r["config"]==("DAMP16" if model=="gdn" else "SR_G32_8")]
        panels.append(sorted(keep,key=lambda r:(list(FEATURES).index(r["feature"]),r["config"])))
    fig,axes=plt.subplots(2,1,figsize=(9.3,8.7),sharex=True,gridspec_kw={"height_ratios":[len(x) for x in panels]})
    exact="#17635e"; changed="#b94926"
    for ax,group,title in zip(axes,panels,["Qwen3.5-9B / GDN","Ling-3.0-tiny / KDA"]):
        lengths={row["long_prefix"] for row in group if row["long_prefix"]}
        suffix=f"  ·  {max(lengths):,}-token long prefix" if lengths else ""
        ax.set_title(title+suffix,loc="left",fontweight="bold",fontsize=13)
        ax.axvline(0,color="#7a8287",linewidth=1)
        for y,row in enumerate(group):
            color=exact if row["documents"]==row["exact_documents"]==2 else changed
            xs=[(v-1)*100 for v in row["short_pairs"]]
            ax.plot([min(xs),max(xs)],[y,y],color=color,alpha=.42)
            ax.scatter(xs,[y]*len(xs),s=12,color=color,alpha=.38)
            ax.scatter([row["paired_4k_percent"]],[y],s=34,marker="D",color=color,zorder=3)
            if row["paired_long_percent"] is not None:
                ax.scatter([row["paired_long_percent"]],[y-.19],marker="s",s=26,facecolors="white",edgecolors=color,zorder=3)
        ax.set_yticks(range(len(group)),[FEATURES[r["feature"]]+"  /  "+r["config"] for r in group],fontsize=9)
        ax.invert_yaxis();ax.grid(axis="x",alpha=.15);ax.tick_params(length=0)
        ax.spines[["top","left","right"]].set_visible(False)
    axes[-1].set_xlabel("Paired change in full-model decode throughput (%)")
    fig.legend(handles=[Line2D([],[],ls="",marker="o",color=exact,label="Two held-out trajectories identical"),
               Line2D([],[],ls="",marker="o",color=changed,label="Trajectory changed"),
               Line2D([],[],ls="",marker="D",color="#59636a",label="4,096-token median"),
               Line2D([],[],ls="",marker="s",markerfacecolor="white",color="#59636a",label="Long-prefix median")],
               loc="lower center",ncol=2,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.36,right=.97,top=.96,bottom=.15,hspace=.42)
    fig.savefig(path/"decode_speed.png",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main(Path(sys.argv[1]))
