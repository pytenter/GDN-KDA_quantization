"""Produce the paper tables and six figures from verified numeric artefacts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from plan import write
from prepare import file_hash,read


GROUPS=("speed8","speed32")
GL={"speed8":"8K","speed32":"32K"}
METHODS={
    "A":"历史接受反馈","B":"前三枚置信度","C":"置信度、熵与分差","D":"草稿隐藏","E":"目标隐藏",
    "F":"完整常规特征","G":"F + 原始状态统计","H":"F + 固定随机 query",
    "I":"F + 目标原始 query","J":"F + 可学习固定 query","K":"F + 草稿条件 query",
    "L":"F + 目标条件 query","M":"F + 联合条件 query","N":"F + 等参数 MLP",
    "O":"M + 打乱状态","P":"M + 打乱 query","D_full":"草稿隐藏，全维线性",
    "E_full":"目标隐藏，全维线性",
}
CONTROL_LABELS={**{f"Fixed{k}":f"固定 k={k}" for k in range(3,8)},
               "Hibana":"Hibana 式","SVIP":"SVIP 式","DLoop-3/6":"DLoop 式 3/6",
               "Oracle":"逐轮 Oracle",**{m:f"{m} · {name}" for m,name in METHODS.items()}}
COLOR={"F":"#495C76","M":"#AD522D","B":"#547F63","I":"#786D95"}
PRIMARY="3/4/5/6/7"


def number(n):
    if n is None:
        return "—"
    if isinstance(n,bool):
        return "是" if n else "否"
    if isinstance(n,(int,np.integer)):
        return f"{n:,}"
    if isinstance(n,str):
        return n
    return f"{n:.3f}"


def ci(values):
    return "—" if values[0] is None else f"[{values[0]:+.3f}, {values[1]:+.3f}]"


def fmt(x):
    return number(x)


class Tables:
    def __init__(self):
        self.content=[]
        self.tex=[]
        self.raw=[]

    def add(self,title,columns,rows):
        rows=[list(r) for r in rows]
        self.raw.append(dict(title=title,columns=columns,rows=rows))
        self.content.extend((f"## {title}","",self.markdown(columns,rows),""))
        tex=[r"\begin{tabular}{l"+"r"*(len(columns)-1)+"}",r"\toprule",
             self.line(columns),r"\midrule",*[self.line(r) for r in rows],r"\bottomrule",r"\end{tabular}"]
        self.tex.append("% "+title+"\n"+"\n".join(tex))

    @staticmethod
    def line(values):
        def safe(x):
            z=fmt(x)
            for first,last in (("&",r"\&"),("_",r"\_"),("%",r"\%"),("#",r"\#")):
                z=z.replace(first,last)
            return z
        return " & ".join(safe(x) for x in values)+r" \\"

    @staticmethod
    def markdown(columns,rows):
        def line(values):
            return "| "+" | ".join(fmt(x).replace("|","\\|") for x in values)+" |"
        return "\n".join([line(columns),line(["---"]+[ "---:" for _ in columns[1:]]),*[line(r) for r in rows]])

    def paragraph(self,text):
        self.content.extend((text,""))


def lookup(rows,*fields):
    return {tuple(x[k] for k in fields):x for x in rows}


def savefig(f,folder,name):
    f.savefig(folder/f"{name}.png",dpi=320,bbox_inches="tight")
    f.savefig(folder/f"{name}.pdf",bbox_inches="tight")
    plt.close(f)


def plots(root,report,conf,match,policy):
    folder=root/"figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":False,"axes.labelsize":10,"axes.titlesize":11,
                         "pdf.fonttype":42,"figure.dpi":130,"legend.frameon":False})
    score=lookup(report,"role","group","method","label")
    f,axs=plt.subplots(1,2,figsize=(8.6,3.6),layout="constrained",sharey=True)
    for a,g in zip(axs,GROUPS,strict=True):
        a.set_title(GL[g]+" independent test")
        for j,c in zip(range(4,8),("#16475A","#438588","#BD762F","#B24549"),strict=True):
            series=[r for r in conf if r["role"]=="test" and r["group"]==g and r["bins"]=="fixed"
                    and r["method"]=="F" and r["label"]==j and r["scope"]=="all_decisions"]
            a.plot([r["confidence"] for r in series],[r["actual_gain"] for r in series],"-o",color=c,label=f"Y{j}")
        a.set(xlabel="Joint probability of first 3 drafts",ylim=(-.02,1.02),xlim=(-.01,1.01))
        a.grid(alpha=.2)
    axs[0].set_ylabel("Observed added-commit rate")
    axs[-1].legend()
    savefig(f,folder,"01-confidence-survival")

    f,axs=plt.subplots(1,2,figsize=(9,4.25),layout="constrained",sharey=True)
    names=list("FGHIJKLMNOP")
    for a,g in zip(axs,GROUPS,strict=True):
        y=np.arange(len(names))
        for j,m in enumerate(names):
            r=score["test",g,m,"macro"]
            mid=r["auroc"]
            low,high=r["auc95"]
            if low is not None:
                a.plot([low,high],[j,j],color="#96A4AD",lw=1.35)
            a.scatter(mid,j,c=COLOR.get(m,"#679395"),s=29,zorder=3)
        a.set(title=GL[g]+" independent test",xlabel="Macro AUROC",yticks=y,yticklabels=names)
        a.axvline(score["test",g,"F","macro"]["auroc"],color=COLOR["F"],ls=":",lw=1)
        a.grid(axis="x",alpha=.2)
    axs[0].invert_yaxis()
    savefig(f,folder,"02-state-reader-auroc")

    f,a=plt.subplots(figsize=(9.4,5.25),layout="constrained")
    frozen=read(root/"fit/frozen/manifest.json")
    layers=read(root/"results/archived/layout.json")["model_layer_ids"]
    arr=np.asarray(frozen["head_score"])
    heat=a.imshow(arr,aspect="auto",cmap="magma",origin="lower")
    for l,h in frozen["probe_checkpoints"]["M"]["spec"]["pairs"]:
        a.scatter(h,l,facecolor="none",edgecolor="#7CD6D0",s=52,lw=1.15)
    a.set(xlabel="Value-state head (zero-based)",ylabel="Model layer (zero-based)",yticks=np.arange(len(layers))[::2],
          yticklabels=layers[::2],title="Development: state association after accounting for draft confidence")
    f.colorbar(heat,ax=a,label="Absolute standardized label residual association")
    savefig(f,folder,"03-layer-head-map")

    f,axs=plt.subplots(1,2,figsize=(8.9,3.6),layout="constrained",sharey=True)
    by=lookup(match,"role","group","label")
    for a,g in zip(axs,GROUPS,strict=True):
        for m,k in (("B","b_rank"),("F","f_rank"),("I","i_rank"),("M","m_rank")):
            xs=[r for r in range(4,8) if by["test",g,r].get(k) is not None]
            a.plot(xs,[by["test",g,r][k] for r in xs],"-o",color=COLOR[m],label=m)
        for j in range(4,8):
            a.annotate(f'n={by["test",g,j]["n"]}',(j,.29),ha="center",fontsize=8,color="#59666E")
        a.axhline(.5,c="#BBBBBB",ls="--",lw=1)
        a.set(xticks=[4,5,6,7],xlabel="Additional draft position",title=GL[g]+" high-confidence matched pairs",ylim=(.25,1.015))
    axs[0].set_ylabel("Fraction ordering the accepted case higher")
    axs[-1].legend()
    savefig(f,folder,"04-matched-confidence-errors")

    f,axs=plt.subplots(1,2,figsize=(9.5,3.6),layout="constrained")
    for a,g in zip(axs,GROUPS,strict=True):
        rows=policy["summary"][g]["policies"]
        control=policy["summary"][g]["best_control"]
        s=rows[control]["net"]
        xs=np.linspace(0,max(.4,max(rows[m]["overhead_ms"] for m in "FGHIJKLMN")*1.7),150)
        for m,c in (("F","#495C76"),("G","#858D81"),("K","#547F63"),("M","#AD522D")):
            r=rows[m]
            ys=100*(r["commit"]/(r["base_ms"]+xs)*1000/s-1)
            a.plot(xs,ys,c=c,label=m)
            a.scatter(r["overhead_ms"],r["vs_control_pct"],color=c,s=29)
        a.axhline(0,c="#B4B4B4",ls="--",lw=1)
        a.set(title=GL[g]+f" vs. {control}",xlabel="Charged decision cost (ms/round)")
    axs[0].set_ylabel("Net throughput change (%)")
    axs[-1].legend()
    savefig(f,folder,"05-cost-and-break-even")

    f,axs=plt.subplots(1,2,figsize=(9.8,4.2),layout="constrained",sharey=True)
    names=("Fixed3","Fixed4","Fixed5","Fixed6","Fixed7","Hibana","SVIP","DLoop-3/6","B","F","G","K","M","N","Oracle")
    for a,g in zip(axs,GROUPS,strict=True):
        pools=policy["summary"][g]["policies"]
        depth=np.asarray([pools[m]["depth_counts"] for m in names])
        cumulative=np.zeros(len(names))
        for j,c in enumerate(("#BFD0D4","#8DB1BC","#5A8FA1","#2C697B","#154355")):
            v=depth[:,j]/depth.sum(1)
            a.barh(np.arange(len(names)),v,left=cumulative,color=c,label=str(j+3))
            cumulative+=v
        a.set(xlabel="Fraction of paired prefixes",title=GL[g]+" independent test",
              yticks=np.arange(len(names)),yticklabels=names,xlim=(0,1))
    axs[0].invert_yaxis()
    axs[-1].legend(ncol=5,title="Draft depth k",loc="lower center",bbox_to_anchor=(.5,-.24))
    savefig(f,folder,"06-depth-choice")


def main(root):
    science=root/"analysis"
    independent=root/"independent"
    fit=root/"fit"
    report=read(science/"scores.json")
    causal=lookup(read(science/"contrasts.json"),"role","group","left","right")
    conf=read(science/"confidence.json")
    matching=read(science/"matched.json")
    inventory=read(science/"inventory.json")
    result=lookup(report,"role","group","method","label")
    freeze=read(fit/"decision-freeze.json")
    models=read(fit/"frozen/manifest.json")
    ablation=read(fit/"screen.json")
    throughput=read(independent/"throughput.json")
    main=throughput[PRIMARY]["test"]
    profile=read(root/"gpu-cost.json")
    paired_dev=read(fit/"pair-sensitivity-development.json")
    paired_test=read(independent/"pair-sensitivity-test.json")
    proof=read(root/"results/qual/qualification.json")
    raw_receipt=read(root/"results/archived/complete.json")
    new_dev=read(root/"results/development/complete.json")
    new_test=read(root/"results/test/complete.json")
    layout=read(root/"results/archived/layout.json")
    gpu=read(root/"results/archived/manifest.json")
    costs=defaultdict(list)
    for p in profile["methods"]:
        if p["path"] in ("live","ablation"):
            costs[p["method"]].append(p)
    best=freeze["best_query"][PRIMARY]
    pairs=models["probe_checkpoints"]["M"]["spec"]["pairs"]
    layers=notation_pairs(pairs,layout["model_layer_ids"])
    state_err=max(p["state_error"]["max_abs"] for p in proof)
    proj_err=max(p["projection_error"]["max_abs"] for p in proof)
    prob_err=max(p["probability"]["max_abs"] for p in profile["validation"])
    direct_equal=sum(p["action_equal"] for p in profile["validation"])
    total_checks=len(profile["validation"])
    t=Tables()
    t.paragraph("# GDN 已提交状态能否预测 MTP 草稿继续收益")
    t.paragraph(
        f"Qwen3.5-9B · 上海租机 {gpu['gpu']} · TP1 · batch 1 · FP32 ReplaySSM 16 · BF16 KV · "
        f"目标与草稿延伸均为 32 路分组 Split-KV。GPU UUID 为 `{gpu['gpu_uuid']}`。SGLang "
        f"`{gpu['sglang']}`、Triton `{gpu['triton']}`、PyTorch `{gpu['torch']}`、CUDA `{gpu['cuda']}`。"
    )
    t.paragraph(
        "实验问题是在第 3 枚候选生成之后，显式读取当时已经提交的 FP32 GDN 状态，能否让后续 4–7 "
        "的接受预测比只用现成的置信度、隐藏向量和历史反馈更准，并带来可兑现的同前缀吞吐。"
    )
    t.paragraph("## 数据与读出核验")
    t.paragraph(
        "SPEED-Bench v1.1 使用冻结 revision `fa4e669bee2a4393c56aa8ed05a7c667897f9590`。8K、32K 各 "
        "64 道开发题、4 道历史复核题、16 道独立测试题。每档开发四折为 48 题拟合、16 题验证。"
        "冻结的输入 ID、哈希和角色分别记录在原题单、补充题单和 `splits.json`。预热题单列。"
    )
    t.paragraph(Tables.markdown(["数据","输入","采集前缀","严格纳入","有可用前缀的题","有问题的行（原因重叠）"],
        [[x["stage"],GL[x["group"]],x["collected"],x["usable"],x["usable_prompts"],
          ", ".join(f"{k}={v}" for k,v in x["failures"].items()) or "0"] for x in inventory]))
    t.paragraph(
        "原 40 题沿实际旧候选和已提交 token 强制回放。原档案的 37,740 条 GPU 计时原样引用。"
        f"归档补采 {raw_receipt['prefixes']:,} 个位置。新开发集的 {new_dev['prefixes']:,} 个位置和新测试集的 "
        f"{new_test['prefixes']:,} 个位置，共有 {new_dev['new_round_timings']+new_test['new_round_timings']:,} 条新增 GPU 计时。"
        "新题对每个前缀用同状态分支，各跑 k=3–7 三遍。收据包含采样边界、实际候选、参考输出和计时。"
        "严格集要求候选嵌套、三个重复稳定、每个深度与统一目标参考一致、提交量单调，并排除长度/EOS 边界。"
        "Yj 是加一枚是否增加提交。严格集内，它等于连续接受到 j 的指示量。"
        "下一枚条件接受率仅在前 j−1 枚都通过的行上计算，分母和预测均见 `analysis/conditional.csv`。"
    )
    t.paragraph(
        "原实验的 2,476 个稳定内部前缀中，有 15 个达不到本轮统一目标参考的对齐条件。"
        "归档严格样本实际为 2,461 个。这些前缀的旧计时、目标参考和筛除原因均可复查。"
    )
    t.paragraph(
        f"实存 checkpoint 为 `{layout['checkpoint_shape']}`，逻辑方向为 V×K，24 个 GDN 层、32 个 value-state "
        "head、16 个 key/query head、K=V=128。状态从当前 checkpoint 和已提交 ring 读取。"
        "MTP 特征来自三个真实词表 logits 的 LM head 输入及所提议 token 的 embedding；目标 h、原生 query "
        "取最近已经过模型处理的已接受位置。当前轮目标验证、未处理补发 token、未来草稿特征均在预测封存点之后。"
    )
    t.paragraph(
        r"令 $widehat{k}_j=k_j/sqrt{sum k_j^2+10^{-6}}$，$a_j=exp(g_j)$，"
        r"$u_j=eta_j(v_j-a_j S_{j-1}widehat{k}_j)$。对从 `base` 到当前写指针的已提交记录应用 "
        r"$S_j=a_j S_{j-1}+u_jwidehat{k}_j^\top$。因此 "
        r"$S_j q=a_j(S_{j-1}q)+u_j(widehat{k}_j^\top q)$。"
        r"GPU 路径以 FP32 tile 在寄存器内复现这段递推，直接写出 $S_j q$ 和 RMS 部分和。"
        r"离线 bank 用共享固定正交基底存 $P_V^\top S_j Q_K$，四个可学习 query 均限制在这组基底内。"
    )
    t.paragraph(
        f"独立 Torch 逐记录重建共 {len(proof)} 个位置。完整状态最大绝对差 {state_err:.3e}，"
        f"投影最大绝对差 {proj_err:.3e}。端到端预测概率最大绝对差 {prob_err:.3e}，"
        f"直接路径与物化路径选深度相同 {direct_equal}/{total_checks}。"
        f"同一真实位置的 CPU 冻结模型与 GPU 端概率最大差 "
        f"{max(p['probability']['max_abs'] for p in profile['frozen_cpu_probability_checks']):.3e}。"
        "平均绝对差、相对 L2、cosine、图内耗时和内存逐项记录于 `qualification.json` 与 `gpu-cost.json`。"
    )
    check_sets=(
        ("完整状态", [p["state_error"] for p in proof]),
        ("状态投影", [p["projection_error"] for p in proof]),
        ("接受概率", [p["probability"] for p in profile["validation"]]),
    )
    t.paragraph(Tables.markdown(["比较","最大绝对误差","平均绝对误差（最大记录）","相对 L2（最大记录）",
                                 "Cosine（最小记录）"],[
        [name,*(f'{max(item[field] for item in rows):.3e}' for field in ("max_abs","mean_abs","l2_relative")),
         f'{min(item["cosine"] for item in rows):.9f}'] for name,rows in check_sets
    ]))
    state_cost=[i for report in proof for i in report["timings"]]
    t.paragraph(Tables.markdown(["读取范围","物化 GPU Graph ms","直接 GPU Graph ms","直接同步 ms","物化额外字节","直接额外字节"],[
        [name,median(p["graph_ms"] for p in full),median(p["graph_ms"] for p in fused),
         median(p["sync_wall_ms"] for p in fused),median(p["extra_allocated_bytes"] for p in full),
         median(p["extra_allocated_bytes"] for p in fused)]
        for name in ("all","one_layer","eight_head","four_head","two_head","one_head")
        for full,fused in [([p for p in state_cost if p["layout"]==name and p["method"]=="materialized"],
                            [p for p in state_cost if p["layout"]==name and p["method"]=="fused_direct"])]
    ]))

    t.add("表 1　独立测试上的预测信息比较",["方法","8K AUROC","32K AUROC","8K Brier","32K Brier"],[
        [f"{m} · {METHODS[m]}",*[result["test",g,m,"macro"][k]
            for k in ("auroc","brier") for g in GROUPS]] for m in METHODS
    ])
    t.paragraph("预测主表平均三个训练种子的概率，分别按 Y4–Y7 等权汇总。逐种子统计、逐标签 AUPRC、BCE、ECE 和按题 bootstrap 区间见 `analysis/scores.csv`。")
    t.add("表 2　State Reader 逐位置 AUROC",["输入","方法","Y4","Y5","Y6","Y7","Macro AUROC"],[
        [GL[g],f"{m} · {METHODS[m]}",*[result["test",g,m,j]["auroc"] for j in (*range(4,8),"macro")]]
        for g in GROUPS for m in "GHIJKLM"
    ])
    t.add("表 3　层、Head、Rank 与实际读取成本",["布局","模型层数","Head 数","Rank","归一化","参数","开发 AUROC",
                                           "Graph ms","Host ms","读取 checkpoint KiB"],[
        [m["spec"]["layout"],len({x[0] for x in models["ablation_checkpoints"][m["key"]]["spec"]["pairs"]}),
         costs[m["key"]][0]["heads"],m["spec"]["rank"],m["spec"]["norm"],costs[m["key"]][0]["params"],
         m["macro"],median(x["graph_ms"] for x in costs[m["key"]]),
         median(x["sync_wall_ms"] for x in costs[m["key"]]),costs[m["key"]][0]["checkpoint_bytes"]/1024]
        for m in ablation["rows"] if m["key"] in costs
    ])
    t.paragraph(
        f"联合条件 query 的冻结配置为 `{ablation['reader']['layout']}`，rank {ablation['reader']['rank']}，"
        f"归一化 `{ablation['reader']['norm']}`。实际模型层与 value head（零起点）为 {layers}。"
        "精确的模型层与 Head 评分仅在各训练折计算，架构和读出布局用开发折外成绩筛选。"
    )

    t.add("表 4　高置信度分组中的第四枚候选",["输入","p1×p2×p3","前缀","题数","未增提交率","F 预测未增","M 预测未增",
                                          "F 假阳性","M 假阳性"],[
        [GL[g],f"{a['lower']:.2f}–{a['upper']:.2f}",a["n"],a["prompts"],a["actual_reject"],
         1-a["predicted_gain"],1-b["predicted_gain"],a["fpr"],b["fpr"]]
        for g in GROUPS for a,b in confidence_rows(conf,g)
    ])
    t.paragraph(
        "表 4 的概率口径为新增提交。前三枚已接受的条件子集和等频分桶另存。"
        "匹配限定前三枚联合概率至少 0.900、前三枚已接受、同长度档、不同题，"
        "对前三枚各概率、熵、分差、上下文长度、过去轮次反馈做最近邻匹配。"
        "按题重采样，在同一对中给真实有收益的一侧更高分视为排序正确。"
    )
    t.paragraph(Tables.markdown(["输入","追加位置","匹配数","F 排序","I 排序","M 排序","I−F 及 95% 区间","M−F 及 95% 区间"],[
        [GL[w["group"]],w["label"],w["n"],w.get("f_rank"),w.get("i_rank"),w.get("m_rank"),
         (fmt(w["native_rank_change"])+" "+ci(w["native_rank95"])) if w["n"] else None,
         (fmt(w["rank_change"])+" "+ci(w["rank95"])) if w["n"] else None]
        for w in matching if w["role"]=="test"
    ]))
    t.add("表 5　额外信息归因对照",["输入","正确 state（M）","打乱 state（O）","随机 query（H）","打乱 query（P）",
                                        "等参数 MLP（N）","M−F 及 95% 区间"],[
        [GL[g],*[result["test",g,m,"macro"]["auroc"] for m in "MOHPN"],
         paired_string(causal["test",g,"M","F"])] for g in GROUPS
    ])
    t.paragraph(Tables.markdown(["输入","AUROC 配对差","差值及 95% 区间","Brier 差","BCE 差"],[
        [GL[g],f"{a}−{b}",paired_string(v),v["brier"],v["logloss"]]
        for g in GROUPS for a,b in (("M","G"),("M","H"),("M","N"),("M","O"),("M","P"),("K","J"),("K","G"))
        for v in [causal["test",g,a,b]]
    ]))

    t.add("表 6　同前缀离线净吞吐",["策略","8K tok/s","32K tok/s","8K 平均 k","32K 平均 k","8K 提交/轮",
                                      "32K 提交/轮","8K 相对冻结固定 %","32K 相对冻结固定 %"],[
        [CONTROL_LABELS[m],*[main[g]["policies"][m][k] for k in ("net","mean_k","commit","vs_fixed_pct") for g in GROUPS]]
        for m in main["speed8"]["policies"]
    ])
    t.paragraph(
        "逐深度用三遍原生 CUDA Graph 真实轮次计时，包含起草、目标验证、接受、Replay 提交和草稿延伸。"
        "分母加入实测特征提取、状态读取、概率模型、动作和一次标量同步。"
        "轮内重新分段的续跑图开销需在线另量；以上净吞吐以原运行图分支为依据。"
        "训练折输出预测的候选分支时间只用于决策。测试时唯一使用事后分支计时挑选动作的是 Oracle。"
        "未扣成本、接受/无效草稿数、预测频率、重复区间和 Oracle 捕获比例见 `independent/throughput.json`。"
        "只准使用 k=3/5/7 的增补结果也在该文件中。"
    )
    t.paragraph(
        "表 6 的固定和无状态比较组由开发集锁定。独立测试中实际吞吐最高的固定深度、"
        "最高的无状态控制器以及候选相对它们的差值另列如下。"
    )
    t.paragraph(Tables.markdown(["输入","固定冠军","无状态冠军","冻结最佳查询","相对固定冠军 %","相对无状态冠军 %"],[
        [GL[g],CONTROL_LABELS[main[g]["best_fixed_observed"]],CONTROL_LABELS[main[g]["best_control_observed"]],
         best[g],main[g]["policies"][best[g]]["vs_best_fixed_observed_pct"],
         main[g]["policies"][best[g]]["vs_best_control_observed_pct"]]
        for g in GROUPS
    ]))
    t.add("表 7　实测开销与相对无 State 的盈亏平衡",["输入","策略","理论可用 ms/轮","实测 Host ms/轮",
        "剩余 ms/轮","净吞吐变化 %","按题 95% 区间"],[
        [GL[g],f"{m} · {METHODS[m]}",p["budget_ms"],p["overhead_ms"],p["remaining_budget_ms"],
         p["vs_control_pct"],ci(p["vs_control_ci"])]
        for g in GROUPS for m in dict.fromkeys(("F","G","J","K","M",best[g]))
        for p in [main[g]["policies"][m]]
    ])
    t.paragraph(Tables.markdown(["方法","实测槽位","Checkpoint KiB","Ring KiB","递推 FLOPs","投影 FLOPs",
         "输出字节","Graph ms","冷缓存 Graph ms","同步 ms","额外 allocator 字节"],[
        [m,len(costs[m]),median([x["checkpoint_bytes"] for x in costs[m]])/1024,
         median([x["ring_unique_bytes"] for x in costs[m]])/1024,
         median([x["replay_approx_flops"] for x in costs[m]]),
         median([x["read_projection_flops"] for x in costs[m]]),
         median([x["rank_output_bytes"] for x in costs[m]]),
         median([x["graph_ms"] for x in costs[m]]),median([x["cold_graph_ms"] for x in costs[m]]),
         median([x["sync_wall_ms"] for x in costs[m]]),median([x["extra_allocated_bytes"] for x in costs[m]])]
        for m in "FGHIJKLMN"
    ]))
    t.paragraph("字节按实际张量元素和所读的独立状态/ring 槽计算。Triton tile 的重复请求与缓存命中会改变硬件 DRAM 流量。RMS 在同一状态读取 kernel 内计算。")
    t.paragraph(
        "GPU Graph 时间包括词表统计、隐藏和 embedding 投影、状态读取、预测和成本模型。"
        "部署开销另计 CPU 历史更新、输入传输及最终的标量同步。折外比较同时保留了 F 和 Hibana，"
        "便于检查以 SVIP 为基准的结论对后端假设是否敏感。"
    )
    t.paragraph(Tables.markdown(["数据","输入","Reader","基准","净变化 %","95% 区间","剩余 ms/轮"],[
        [p["role"],GL[p["group"]],p["reader"],CONTROL_LABELS[p["comparator"]],p["gain_pct"],
         ci(p["gain95"]),p["additional_budget_ms"]]
        for p in paired_dev["pairs"]+paired_test["pairs"] if p["reader"]==best[p["group"]]
    ]))
    t.add("表 8　连续在线验证条件",["输入","开发集最佳查询","无 State 比较组","净增益 %","95% 区间","判定"],[
        [GL[g],w["reader"],CONTROL_LABELS[w["comparator"]],w["net_gain_pct"],ci(w["paired_interval"]),
         "满足在线门槛，见在线独立收据" if w["advance"] else "开发配对证据未通过门槛"]
        for g,w in freeze["online_gate"].items()
    ])
    t.paragraph(
        "在线门槛看开发集最佳查询相对最强无状态控制器的同题配对。"
        "上一轮逐枚 SVIP 在线实现的 eager 开销来自旧运行，当前表使用同前缀真实分支加本轮测得的熵及同步成本。"
        "当前研究的状态方案和 SVIP 继续草稿的图切换仍需端到端量测。"
    )

    t.paragraph("## 真实文本对照")
    for j,r in enumerate(read(science/"high-confidence-examples.json"),1):
        if not r["available"]:
            t.paragraph(f"**{j}. {r['title']}。** 独立测试中没有符合预设条件的样本。")
            continue
        first=", ".join(fmt(x) for x in r["p123"])
        key=r["candidates"][3]
        delta="。此例显示预测分数变化" if not r["changed_class"] else ""
        t.paragraph(
            f"**{j}. {r['title']}。** {GL[r['group']]} 题 `{r['prompt_id']}`，已生成 {r['position']} token。"
            f"前三枚 p=({first})，联合 p={r['joint']:.3f}。第四枚 token ID 为 {key['id']}，"
            f"F 给新增提交概率 {r['f4']:.3f}，M 给 {r['m4']:.3f}。"
            f"k=7 实际连续接受 {r['accepted']} 枚，第四枚追加收益为 {int(r['y4'])}{delta}。"
            f"扣成本的冻结策略分别选择 k={r['f_action']} 和 k={r['m_action']}，"
            f"两条实测分支分别提交 {r['f_commit']} 和 {r['m_commit']} token。"
        )
        before=" ".join(r["text_before"].split()).replace("`","′")
        after=" ".join(r["commit_text"].split()).replace("`","′")
        token=key["text"].replace("`","′")
        t.paragraph(f"> 已提交文本片段「{before}」\n>\n> 草稿第四枚「{token}」，该轮实际提交「{after}」。")
    conclusions(t,result,causal,matching,main,freeze,models,layers)
    t.paragraph(
        "复算数据位于 [逐前缀预测](analysis/predictions.jsonl)、[统计原表](analysis/)、"
        "[离线吞吐与配对](independent/throughput.json)、[GPU 读出收据](gpu-cost.json) 和 [实际运行记录](results/)。"
        "方法来源、复跑命令和源码见 [README](README.md) 与 [相关论文](RELATED_WORK.md)。"
    )
    (root/"summary.md").write_text("\n".join(t.content)+"\n")
    (root/"tables.tex").write_text("% Requires booktabs.\n\n"+"\n\n".join(t.tex)+"\n")
    write(science/"paper-tables.json",t.raw)
    plots(root,report,conf,matching,dict(summary=main))
    print("READER_REPORT",root/"summary.md",flush=True)


def notation_pairs(pairs,layers):
    return "、".join(f"{layers[l]}/{h}" for l,h in pairs)


def paired_string(row):
    return f'{row["auc"]:+.3f} {ci(row["auc95"])}'


def confidence_rows(conf,g):
    chosen=[r for r in conf if r["role"]=="test" and r["group"]==g and r["scope"]=="all_decisions"
            and r["bins"]=="fixed" and r["label"]==4 and r["method"] in ("F","M")]
    buckets=lookup(chosen,"bucket","method")
    for k in sorted({r["bucket"] for r in chosen}):
        yield buckets[k,"F"],buckets[k,"M"]


def judgment(row):
    lo,hi=row["auc95"]
    if lo is None:
        return "区间无法估计"
    return "提升区间高于零" if lo>0 else ("下降区间低于零" if hi<0 else "区间跨零")


def conclusions(t,s,c,matched,rate,freeze,models,layers):
    best=freeze["best_query"][PRIMARY]
    t.paragraph("## 十个研究判断")
    for i,(a,b,label) in enumerate((("M","F","联合查询相对完整常规特征"),
             ("M","G","联合查询相对原状态统计"),("K","J","草稿条件 query 相对可学习固定 query")),1):
        details="；".join(f"{GL[g]} {paired_string(c['test',g,a,b])}，{judgment(c['test',g,a,b])}" for g in GROUPS)
        t.paragraph(f"{i}. **{label}。** 独立测试宏 AUROC 差为 {details}。")
        if i==1:
            original="；".join(f"{GL[g]} {paired_string(c['test',g,'I','F'])}" for g in GROUPS)
            t.paragraph(
                f"原生 query 读取的 I−F 为 {original}。两个区间都跨零。"
                "本轮这组读法在既定置信度和隐藏特征之外，尚无跨长度稳定的新增预测证据。"
            )
    details=[]
    for g in GROUPS:
        r=next(v for v in matched if v["role"]=="test" and v["group"]==g and v["label"]==4)
        details.append(f"{GL[g]} 有 {r['eligible_error']}/{r['eligible']} 个第四枚错误，可匹配 {r['n']} 对"+
                       (f"，M−F 排序差 {r['rank_change']:+.3f} {ci(r['rank95'])}" if r["n"] else ""))
    t.paragraph("4. **高置信度错误。** 已成功通过前三枚时，"+"；".join(details)+
                "。只有少量匹配样本，排序差的方向随位置变化。本轮保留了真实纠正和误拦两种案例。")
    hp=models["probe_checkpoints"]["M"]["spec"]
    t.paragraph(f"5. **读取范围。** 开发集冻结的是 rank {hp['rank']}、`{hp['norm']}`，层/Head 为 {layers}。完整布局扫描见表 3。")
    details="；".join(f"{GL[g]} "+", ".join(f"M−{b} {paired_string(c['test',g,'M',b])}" for b in "NOP") for g in GROUPS)
    t.paragraph(f"6. **额外参数和正确状态。** {details}。等参数、打乱状态与打乱 query 同看，才能判断正确状态本身的贡献。")
    details="；".join(f"{GL[g]} {best[g]} 实测 {rate[g]['policies'][best[g]]['overhead_ms']:.3f} ms/轮，"
        f"剩余 {rate[g]['policies'][best[g]]['remaining_budget_ms']:+.3f} ms/轮" for g in GROUPS)
    t.paragraph(f"7. **成本。** {details}。正的剩余是扣掉控制器后的可用时延预算。")
    details="；".join(f"{GL[g]} {best[g]} {rate[g]['policies'][best[g]]['net']:.3f} tok/s，"
        f"与锁定无状态比较组相差 {rate[g]['policies'][best[g]]['vs_control_pct']:+.3f}% "
        f"{ci(rate[g]['policies'][best[g]]['vs_control_ci'])}" for g in GROUPS)
    t.paragraph(f"8. **与深度基线相比。** {details}。Hibana、SVIP、DLoop 和五档固定深度均见表 6。")
    advances=[g for g in GROUPS if freeze["online_gate"][g]["advance"]]
    if advances:
        t.paragraph("9. **KDA 迁移。** 开发集有入围策略，先用真实在线证明节省可以兑现，再决定移到逐通道衰减的 KDA。")
        t.paragraph("10. **ACL 论据。** 还需把实际在线变化、输出一致性和跨模型覆盖与预测收益合起来判断。")
    else:
        t.paragraph("9. **KDA 迁移。** 当前优先保留可复算的对照和同步开销证据。若继续迁移，先验证 KDA 能否在独立样本上取得同等预算下的增量。")
        t.paragraph("10. **ACL 论据。** 当前证据支持一个关于冻结原生 MTP 的可证伪机制研究。以在线自适应加速为核心的投稿结论还需要稳定的真实在线收益和跨模型验证。")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
