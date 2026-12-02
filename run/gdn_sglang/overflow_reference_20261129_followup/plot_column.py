"""Plot the recorded and two independently recomputed histories of the selected failing coordinate."""
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import reference as ref


def main(folder):
    meta = json.loads((folder/"first_bad_write.json").read_text())
    with np.load(folder/"fault_step.npz", allow_pickle=False) as src:
        row = dict(src)
    with np.load(folder/"real_column_history.npz", allow_pickle=False) as src:
        sample = {key:src[key] for key in ("q","k","value","a","b","b_dtype","actual_high")}
    n,kpos,slot = meta["step"],meta["logical_k"],meta["slot"]
    _,keys,decays,betas,vals = ref.prepare(sample,row)
    hi,lo = row["high_idx"],row["low_idx"]
    state = ref.unpack(hi,lo,row["initial_high"],row["initial_codes"],row["initial_scale"])
    curves = {"实际融合内核":np.abs(sample["actual_high"][:n+1,slot].astype(float))}
    for name,mixed in (("独立 CPU 混合精度",True),("独立 CPU 全浮点",False)):
        current = state.copy()
        path = np.full(n+1,np.nan)
        path[0] = abs(current[kpos])
        for i in range(n):
            aged = current*decays[i]
            current = aged + keys[i]*(betas[i]*(vals[i]-np.dot(aged,keys[i])))
            if mixed:
                current = ref.unpack(hi,lo,*ref.pack(current,hi,lo,np.float16))
            path[i+1] = abs(current[kpos])
            if not np.isfinite(current).all():
                break
        curves[name] = path

    fontpath = subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC"],text=True).strip()
    font_manager.fontManager.addfont(fontpath)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=fontpath).get_name(),"axes.unicode_minus":False})
    fig,ax=plt.subplots(figsize=(8.4,4.25),layout="constrained")
    colors=("#234e78","#d07e17","#227855")
    for (name,values),color,style in zip(curves.items(),colors,("-","--","-")):
        xs,ys=[],[]
        for start in range(0,n+1,256):
            block=values[start:start+256]
            good=np.flatnonzero(np.isfinite(block) & (block>0))
            if len(good):
                offset=good[np.argmax(block[good])]
                xs.append(start+offset)
                ys.append(block[offset])
        ax.plot(xs,ys,color=color,ls=style,lw=1.65,label=name)
    ax.axhline(ref.BOUNDARY,color="#9e4540",lw=.9,ls=":")
    ax.scatter([n],[ref.BOUNDARY],color="#9e4540",marker="^",s=35,zorder=6)
    ax.annotate("实际写回溢出",xy=(n,ref.BOUNDARY),xytext=(-5,7),textcoords="offset points",ha="right",fontsize=9)
    ax.set(yscale="log",xlabel="解码步数",ylabel="该坐标的绝对值（每 256 步取峰值）",
           title=f"第 10 题 · 按校准收益选行 · 层 {meta['layer']}，头 {meta['head']}，K={kpos}，V={meta['v']}")
    ax.grid(axis="y",alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper left",frameon=True,facecolor="white",edgecolor="none",framealpha=1.,fontsize=9)
    fig.savefig(folder/"state_history.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    with np.errstate(over="ignore",invalid="ignore"):
        main(Path(sys.argv[1]))
