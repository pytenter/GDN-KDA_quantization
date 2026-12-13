"""Build the Chinese experiment report directly from approved reductions."""

from argparse import ArgumentParser
from collections import Counter
from statistics import median
from pathlib import Path

from analyze import GROUPS, PANELS
from plan import write
from prepare import read


LABEL={"speed8":"8K","speed32":"32K"}


def number(x,unit=""):
    return "—" if x is None else f"{x:.3f}{unit}"


def interval(lo,hi,unit=""):
    return f"[{number(lo,unit)}, {number(hi,unit)}]"


def table(out,head,rows):
    out.extend(["","| "+" | ".join(map(str,head))+" |",
                "| "+" | ".join(["---"]*len(head))+" |"])
    out.extend("| "+" | ".join(map(str,r))+" |" for r in rows)
    out.append("")


def take(rows,**fields):
    return [r for r in rows if all(r[key]==value for key,value in fields.items())]


def one(rows,**fields):
    r,=take(rows,**fields)
    return r


def value_cell(row):
    return f"{number(row['auroc'])} {interval(row['auroc_lo'],row['auroc_hi'])}"


def phase_check(root,phase):
    base=root/"results"/phase
    complete=read(base/"complete.json")
    assert complete["passed"] and (root/f"ops/{phase}.exit").read_text().strip()=="0"
    receipts=[read(f) for f in sorted((base/"receipts").glob("*.json"))]
    assert len(receipts)==complete["prompts"]
    pair=[r["archive_crosscheck"] for r in receipts if r.get("archive_crosscheck")]
    return dict(prompts=len(receipts),prefixes=complete["prefixes"],rounds=complete["round_timings"],
                exact=sum(r["matched"] for r in pair),prior=sum(r["total"] for r in pair),
                eos=sum(r["stop"]["type"]=="stop" for r in receipts))


def ablation(out,result):
    for group in GROUPS:
        for decision,label in (("pre","轮前"),("intra","轮内")):
            group_metrics=take(result["metrics"],group=group,decision=decision)
            if not group_metrics:
                continue
            dev=take(group_metrics,role="development")
            held=take(group_metrics,role="holdout")
            out.extend([f"### {LABEL[group]} · {label}","",
                        "单元格为 AUROC 与按提示重采样的 95% 区间。"])
            table(out,["开发集特征组合",*["Y"+str(j) for j in range(4,8)]],[
                [name,*[value_cell(one(dev,j=j,panel=name)) for j in range(4,8)]]
                for name in PANELS if take(dev,panel=name)
            ])
            if held:
                table(out,["独立集特征组合",*["Y"+str(j) for j in range(4,8)]],[
                    [name,*[value_cell(one(held,j=j,panel=name)) for j in range(4,8)]]
                    for name in PANELS if take(held,panel=name)
                ])
    out.extend(["### GDN 的配对增量","",
                "在相同前缀与相同训练划分内分别拟合。区间基于两组分数在同一批提示上的配对差值。"])
    panel_pairs=[
        ("常规","常规+GDN"),("常规","常规+GDN同环四层"),
        ("常规","常规+GDN完整"),("常规","常规+Attention"),
        ("常规+原始Hidden","常规+原始Hidden+GDN"),
    ]
    rows=[]
    for first,second in panel_pairs:
        for group in GROUPS:
            for role,cohort in (("development","开发"),("holdout","独立")):
                for decision,label in (("pre","轮前"),("intra","轮内")):
                    found=take(result["incremental"],group=group,role=role,decision=decision,before=first,after=second)
                    if found:
                        cells=[f"{number(r['delta'])} {interval(r['lo'],r['hi'])}" for r in sorted(found,key=lambda x:x["j"])]
                        rows.append([LABEL[group],cohort,label,second,*cells])
    table(out,["输入","题集","决策","加入后的特征","ΔY4","ΔY5","ΔY6","ΔY7"],rows)
    out.append("AUPRC、Brier、ECE 和 Log Loss，及逐前缀的监督标签与预测概率，见 [prediction_metrics.csv](analysis-dense/prediction_metrics.csv) 与 [predictions.csv](analysis-dense/predictions.csv)。")


def replay_tables(out,result):
    out.extend(["## 同前缀离线回放","","吞吐是合计提交 token 除以合计 GPU 轮次墙钟。历史方法读取冻结 k=3 参考轨迹的历史反馈。Oracle 事后看到每档收益与耗时，仅表示回放条件下的收益上限。",""])
    for role,label in (("development","开发题（分组交叉验证）"),("holdout","独立题")):
        rows=take(result["replay"],role=role)
        if not rows:
            continue
        names=list(dict.fromkeys(r["method"] for r in rows))
        out.append(f"### {label}")
        data=[]
        for method in names:
            line=[method]
            for g in GROUPS:
                got=take(rows,group=g,method=method)
                if not got:
                    line.extend(["—"]*3)
                    continue
                r,=got
                line.extend([number(r["tok_s"]),number(r["vs_fixed5"],"%"),number(r["vs_best_fixed"],"%")])
            data.append(line)
        table(out,["方法","8K tok/s","8K Δ固定5","8K Δ最佳固定","32K tok/s","32K Δ固定5","32K Δ最佳固定"],data)
    out.extend([
        "置信区间与每档深度选择数量见 [replay.csv](analysis-dense/replay.csv)。"
        "验证输出与统一参考全部一致的前缀另见 [replay_agreeing.csv](analysis-dense/replay_agreeing.csv)。"
        "重复计时拆分后重新估计 oracle 的收益见 [oracle_retest.csv](analysis-dense/oracle_retest.csv)。",
        "对照各位置的累计接受率与条件接受率见 [survival.csv](analysis-dense/survival.csv)。",
    ])
    table(out,["题集","输入","追加位置","前缀","参考多提交轮数","实际增／减轮数","平均增加 ms/轮"],[
        [r["role"],LABEL[r["group"]],r["j"],r["n"],r["ref_extra"],
         f"{r['actual_more']} / {r['actual_less']}",number(r["extra_ms"])] for r in result["marginal"]
    ])


def causal_comparison(out,result):
    out.extend(["## 历史和草稿分布","",
                "历史反馈能否告诉我们下一轮值得加深，使用历史特征的预测表和 Hibana、实测成本 EMA 的"
                "回放吞吐共同判断。轮内分布要在生成当前候选后才可读取。"])
    metrics=result["metrics"]
    rows=[]
    names=("历史接受反馈","MTP Confidence","MTP Entropy","MTP Top-8 近似熵","MTP Margin",
           "Target Hidden State","Target Hidden 原始线性","Attention统计","GDN低成本统计")
    for g in GROUPS:
        for role in ("development","holdout"):
            for name in names:
                line=[]
                for decision in ("pre","intra"):
                    r=take(metrics,group=g,role=role,decision=decision,panel=name)
                    values=[x["auroc"] for x in r if x["auroc"] is not None]
                    line.append(number(sum(values)/len(values)) if values else "—")
                if line!=["—","—"]:
                    rows.append([LABEL[g],role,name,*line])
    table(out,["输入","题集","特征","轮前宏均 AUROC","轮内宏均 AUROC"],rows)


def gpu_costs(out,result):
    out.extend(["## 特征采集代价","","独立诊断测得中位数，括号为第 10、90 百分位。E1 为本轮最近提交位置的逻辑状态重放。四层环统计的主机时间包含聚合与读取。"])
    names=("E1 逻辑状态 GPU","E2 全层环统计 GPU","E3 四层环统计 GPU","E3 四层含主机",
           "草稿全熵 GPU","草稿 Top-8 熵 GPU","草稿全熵含主机","草稿 Top-8 熵含主机")
    table(out,["统计","8K ms","32K ms"],[
        [name,*[f"{number(result['auxiliary_costs'][g][1][i])} "
                 f"{interval(result['auxiliary_costs'][g][0][i],result['auxiliary_costs'][g][2][i])}"
                if g in result["auxiliary_costs"] else "—" for g in GROUPS]]
        for i,name in enumerate(names)
    ])
    out.append("下表的开销预算表示相对同时间点常规选择器能加上多少毫秒/前缀而保持同速。负预算对应回放已更慢。"
               "四层均值版本用实测特征聚合与主机读取成本逐前缀扣除。"
               "E2 时间覆盖环统计 kernel。全层 Q/K/V 归约和诊断探针的分类计算在该计时之外。")
    table(out,["题集","输入","方法","允许额外 ms","95% 区间","实测额外 ms","计入开销的 tok/s"],[
        [r["role"],LABEL[r["group"]],r["method"],number(r["break_even_ms"]),
         interval(*r["band_ms"]),number(r["measured_mean_ms"]),number(r["charged_tok_s"])]
        for r in result["state_cost_budget"]
    ])


def focused_report(out,root):
    path=root/"analysis-focused-state/summary.json"
    if not path.exists():
        return
    data=read(path)
    selected=read(root/"analysis-dense/head_selection.json")
    layers=Counter(r["selected_layer"] for r in selected)
    heads=Counter((r["layer"],r["value_head"]) for r in selected)
    layer,count=layers.most_common(1)[0]
    (head_layer,head),head_count=heads.most_common(1)[0]
    actual=[i for i in range(32) if i%4!=3]
    out.extend(["## 训练折选层和选头补充","","针对 Y5～Y7，每折仅用训练题选择位置。"
                f"最常选到 GDN 紧凑层 {layer}（模型层 {actual[layer]}），共 {count}/{len(selected)} 次。"
                f"最常选到紧凑层 {head_layer} 的 V head {head}（模型层 {actual[head_layer]}），"
                f"共 {head_count}/{len(selected)} 次。层和头均从零计数。",
                "补充回放只向常规诊断探针增加冻结训练折选出的单层或单头。"
                "单层或单头的在线读取成本尚无专门计时，下表给出最多能承受的额外时间。"])
    names={"ring_layer":"单层环统计","ring_head":"单头环统计","ring_both":"单层与单头环统计",
           "logical_both":"单层与单头完整逻辑状态"}
    table(out,["输入","决策","追加特征","独立集 tok/s","相对常规","95% 区间","可承担的 ms/轮"],[
        [LABEL[r["group"]],r["decision"],names[r["panel"]],number(r["tok_s"]),number(r["gain_pct"],"%"),
         interval(r["lo"],r["hi"],"%"),number(r["spare_ms"])]
        for r in data["replay"] if r["role"]=="holdout" and r["panel"] in names
    ])
    out.append("训练折的层与头、同题增量和逐位置 AUC 见 [analysis-focused-state](analysis-focused-state/)。")


def online_tables(out,online):
    out.extend(["## 真实连续生成","","每档使用原始 16 条提示，CUDA Graph 捕获、预热及样本间导出在计时之外。Hibana 在连续生成中读取自己的接受历史。正式的纯解码统计以首包后的实际提交 token 为分子。"])
    table(out,["输入","方法","请求","纯解码 tok/s","含 prefill tok/s","TTFT s","整题 s","草稿/轮",
               "接受草稿/轮","提交/轮","墙钟 ms/轮","决策 ms/轮","显存峰值 MiB"],[
        [LABEL[r["group"]],r["method"],r["n"],*[number(r[k]) for k in
         ("tok_s","total_tok_s","ttft","e2e","mean_draft","mean_accepted","mean_committed","wall_ms","decision_ms","peak_device_mib")]]
        for r in online["results"]
    ])
    table(out,["输入","方法","题均输出 token","自然 EOS","到上限","切换数","深度分布 %",
               "提案／验证／延伸 CUDA Graph %","提案／验证／延伸 GPU ms/轮","各重复 tok/s","同方法重复一致题"],[
        [LABEL[r["group"]],r["method"],number(r["output_mean"]),r["stop"].get("stop",0),r["stop"].get("length",0),
         r["switches"],"，".join(f"k{k} {100*v:.3f}" for k,v in r["depth_fraction"].items()),
         " / ".join(number(100*r["graph"][k]) for k in ("proposal","target","extend")),
         " / ".join(number(r["gpu_ms"].get(k)) for k in ("proposal","target_verify","draft_extend")),
         " / ".join(number(x["tok_s"]) for x in r["repeats"]),
         f"{r['repeated_output_equal']} / {r['repeated_output_total']}" if "repeated_output_total" in r else "—"]
        for r in online["results"]
    ])
    if online["paired"]:
        rows=[]
        for g in GROUPS:
            for method in sorted({x["method"] for x in online["paired"]}):
                cases=take(online["paired"],group=g,method=method)
                if not cases:
                    continue
                ratios=[r["ratio"] for r in cases]
                rows.append([LABEL[g],method,len(cases),sum(r["output_equal"] for r in cases),
                    number(median(ratios),"×"),interval(min(ratios),max(ratios),"×"),
                    number(median(r["output_delta"] for r in cases)),
                    number(median(r["e2e_ratio"] for r in cases),"×") if "e2e_ratio" in cases[0] else "—"])
        table(out,["输入","相对固定 k=5","同题同重复对数","输出哈希一致数","逐题吞吐倍数中位数",
                   "范围","输出长度中位差","整题耗时中位倍数"],rows)
        table(out,["输入","方法","子集","对数","提示数","总吞吐比","按题 95% 区间"],[
            [LABEL[r["group"]],r["method"],label,data["n"],data["prompts"],
             number(data["relative"],"×"),interval(data["lo"],data["hi"],"×")]
            for r in online.get("paired_throughput",[])
            for label,data in (("全量",r["all"]),("相同输出",r["output_equal"])) if data
        ])
    if online["missing"]:
        table(out,["缺测","进程退出码"],[list(x.values()) for x in online["missing"]])
    out.append("CUDA Graph 与 FP32/BF16 状态证据保存在 [online-job/](online-job/)。GPU 分项用独立诊断请求采集，正式吞吐不含探针同步。")
    out.append("决策列记录 CPU 墙钟，包含读取上一轮接受结果或当前熵时的 GPU 等待。"
               "其中有些等待和已经提交到 GPU 的计算重叠，整轮墙钟已计入实际开销。"
               "诊断中的阶段 CUDA event 间隔也包含 GPU 等待 CPU 发起下一步的空档。")
    if online["paired"] and "first_fork" in online["paired"][0]:
        out.append("逐题首次分叉的输出位置和端到端数据见 [online_pairs.csv](analysis-online/online_pairs.csv)。")
    rows=[]
    for g in GROUPS:
        base=take(online["results"],group=g,method="fixed5")
        if not base:
            continue
        ref,=base
        for r in take(online["results"],group=g):
            if r["method"]=="fixed5":
                continue
            def stage_delta(name):
                x,y=r["gpu_ms"].get(name),ref["gpu_ms"].get(name)
                return number(x-y) if x is not None and y is not None else "—"
            rows.append([LABEL[g],r["method"],number(r["wall_ms"]-ref["wall_ms"]),
                number(r["mean_committed"]-ref["mean_committed"]),
                *[stage_delta(k) for k in ("proposal","target_verify","draft_extend")]])
    table(out,["输入","相对固定 k=5","整轮墙钟差 ms","每轮提交差","草稿提案差 ms",
               "目标验证差 ms","草稿延伸差 ms"],rows)


def conclusions(out,result,online):
    out.extend(["## 九项判断",""])
    complete_online=online and all(len(take(online["results"],group=g))==3
        and all(r["n"]==48 for r in take(online["results"],group=g)) for g in GROUPS)
    if complete_online:
        descriptions=[]
        for g in GROUPS:
            rows=take(online["results"],group=g)
            order=sorted(rows,key=lambda r:-r["tok_s"])
            same_repeat=[all(x["tok_s"]>y["tok_s"] for x,y in zip(order[0]["repeats"],r["repeats"]))
                         for r in order[1:]]
            note="三个重复均领先" if all(same_repeat) else "重复中领先方向有变化"
            relative=take(online.get("paired_throughput",[]),group=g,method=order[0]["method"])
            if relative:
                band=relative[0]["all"]
                note+=f"，相对固定 k=5 的按题区间为 {interval(band['lo'],band['hi'],'×')}"
            descriptions.append(f"{LABEL[g]} 的实测最高为 {order[0]['method']}，"
                                f"{number(order[0]['tok_s'])} tok/s，{note}")
        out.append("1. **实际方法选择。** "+"。".join(descriptions)+"。")
    else:
        out.append("1. **实际方法选择。** 连续生成的正式对照尚未齐备。已通过的实测行与离线排序见各自主表。")

    gaps=[]
    for g in GROUPS:
        dev=take(result["replay"],group=g,role="development")
        if not dev:
            continue
        eligible=[r for r in dev if r["method"] in (
            "Hibana-style EMA","EMA+实测成本","SVIP-style","AMTP-style","CurveK-style")]
        winner=max(eligible,key=lambda r:r["tok_s"])
        maximum=one(dev,method="Per-round Oracle")
        gaps.append(f"{LABEL[g]} 已有方法里 {winner['method']} 的回放为 {number(winner['tok_s'])} tok/s，"
                    f"逐轮 oracle 为 {number(maximum['tok_s'])} tok/s，后者高 "
                    f"{number(100*(maximum['tok_s']/winner['tok_s']-1),'%')}")
    out.append("2. **距逐轮 oracle 的空间。** "+"。".join(gaps)+"。这些百分比来自同前缀回放。")

    held=[r for r in result["incremental"] if r["role"]=="holdout" and r["before"]=="常规"
          and r["after"]=="常规+GDN"]
    sure=[r for r in held if r["lo"] is not None and r["lo"]>0]
    negative=[r for r in held if r["hi"] is not None and r["hi"]<0]
    if held:
        out.append(f"3. **独立信息。** 常规特征加 GDN 的独立集比较共 {len(held)} 格。"
                   f"正向且区间完全高于零的有 {len(sure)} 格，负向且区间完全低于零的有 {len(negative)} 格。"
                   "原始全维目标隐藏探针与注意力增量也用同一批前缀配对。")
        out.append("   目标隐藏和草稿分布来自已经经过 GDN 的模型前向。消融检验的是额外读取原始递归状态统计"
                   "能否继续改善深度选择。")
    else:
        out.append("3. **独立信息。** 本阶段只有原始提示的交叉验证，独立题尚无结论。")

    metrics=result["metrics"]
    candidates=("GDN Gate","GDN更新残差","GDN完整状态变化","GDN低成本统计","GDN四层环统计")
    panels=[]
    for g in GROUPS:
        names={}
        for name in candidates:
            rows=take(metrics,group=g,role="development",decision="pre",panel=name)
            values=[r["auroc"] for r in rows if r["auroc"] is not None]
            if values:
                names[name]=sum(values)/len(values)
        if names:
            best=max(names,key=names.get)
            panels.append(f"{LABEL[g]} {best} 的四个追加位置宏平均 AUROC 最高为 {names[best]:.3f}")
    out.append("4. **最有用的 GDN 信号。** "+"。".join(panels)+"。"
               "逐层和训练内选头的结果见 layers.csv。完整逻辑状态的重放成本和可读取环记录的成本分别列在上表。")

    costs=[r for r in result["state_cost_budget"] if r["role"]=="holdout" and r["measured_mean_ms"] is not None]
    due=[r for r in costs if r["break_even_ms"]>r["measured_mean_ms"]]
    credible=[r for r in due if r["band_ms"][0] is not None and r["band_ms"][0]>r["measured_mean_ms"]]
    out.append(f"5. **能否覆盖成本。** 独立集的四层低成本比较中有 {len(due)}/{len(costs)} 格"
               f"按点估计能覆盖现有采集开销，有 {len(credible)} 格按重采样区间下限仍能覆盖。"
               "此处使用实测核及主机读取成本，未包含未来融合实现的假想收益。")

    directions=[]
    for g in GROUPS:
        q=take(result["replay"],group=g,role="holdout") or take(result["replay"],group=g,role="development")
        if not q:
            continue
        pre=one(q,method="轮前 常规")
        intra=one(q,method="轮内 常规")
        directions.append(f"{LABEL[g]} 的常规轮前与轮内诊断回放为 {pre['tok_s']:.3f}／{intra['tok_s']:.3f} tok/s")
    out.append("6. **轮前或轮内。** "+"。".join(directions)+"。"
               "对应的可部署比较使用实际 Hibana 与实际 SVIP 的测量，包含真实同步与提前停止成本。")

    evidence=[r for r in result["incremental"] if r["role"]=="holdout"
              and r["after"]=="常规+GDN同环四层" and r["lo"] is not None and r["lo"]>0]
    ready=any(
        all(any(r["group"]==g and r["method"]==f"{method} 常规+GDN同环四层" for r in credible)
            and any(r["group"]==g and r["decision"]==direction and r["j"]==j for r in evidence)
            for g in GROUPS)
        for direction,method in (("pre","轮前"),("intra","轮内")) for j in range(4,8)
    )
    if ready:
        out.append("7. **是否继续状态感知研究。** 两档独立提示都有独立预测和可覆盖采集开销的证据。"
                   "低成本规则接入真实连续解码后的收益由单独收据判定。")
    else:
        out.append("7. **是否继续状态感知研究。** 当前证据不足以支持把 GDN 信号接进在线控制器。"
                   "回放上的个别提升保留为诊断观察。")
    out.append("8. **是否迁移 KDA。** 本轮只覆盖 GDN。KDA 的逐通道门控和草稿需要独立验证，"
               "当前测量只能作为下一模型的实验设计依据。")
    out.append("9. **证据范围。** 独立集按提示划分和渲染哈希去重，统计结论限定于本卡与本批 8K/32K 请求。"
               "更高 batch、其他采样、其他模型、融合统计与部署后的状态感知收益仍需独立实测。")
    return ready


def make(root):
    orig=phase_check(root,"original")
    dense=phase_check(root,"dense")
    result=read(root/"analysis-dense/analysis.json")
    manifest=read(root/"results/dense/manifest.json")
    online_file=root/"analysis-online/online.json"
    online=read(online_file) if online_file.exists() else None
    assert (orig["prompts"],orig["prefixes"],orig["rounds"],orig["exact"],orig["prior"])==(32,288,4320,4320,4320)
    assert dense["exact"]==dense["prior"]==4320 and dense["prompts"]==40
    assert dense["prefixes"]==result["prefixes"] and dense["rounds"]==result["real_round_timings"]
    out=["# Qwen3.5-9B 的自适应 MTP 动机实验","",
         f"原始轨迹 32 题、288 个前缀和 4,320 次计时全部复核。"
         f"加密数据为 {dense['prompts']} 题、{dense['prefixes']:,} 个前缀和 {dense['rounds']:,} 次计时。"
         f"其中 {result['tested']:,} 个内部前缀具备可嵌套且重复稳定的预测标签。"
         f"{result['same_as_reference']:,} 个前缀的所有深度与统一参考提交序列一致。","",
         "上海普通 RTX 4090，TP1、batch 1、BF16 KV、FP32 ReplaySSM 16 槽，"
         "目标验证与草稿延伸均为 32 路全历史分组 Split-KV。SPEED-Bench v1.1，"
         "冻结贪心输入、自然 EOS、每题 4,096 token 上限。","",
         f"SGLang {manifest['sglang']}、PyTorch {manifest['torch']}、Triton {manifest['triton']}、CUDA {manifest['cuda']}。",
         "",
         "旧主表内部样本为每个长度 128 个前缀，固定 k=5 分别是 122.105 和 127.069 tok/s。"
         "逐轮 oracle 的历史增益为 18.954% 和 17.514%，按题固定的历史 oracle 为 6.119% 和 3.742%。"
         "本轮历史对照重新核对逐前缀与候选收据。","",
         "## 题目与样本",""]
    table(out,["输入","题集","提示数","前缀数"],[[LABEL[x["group"]],x["role"],x["prompts"],x["prefixes"]]
                                             for x in result["validation"]])
    table(out,["阶段","提示数","前缀数","计时数","与归档逐分支匹配","自然 EOS 提示数"],
          [[name,r["prompts"],r["prefixes"],r["rounds"],f"{r['exact']} / {r['prior']}",r["eos"]]
           for name,r in (("原前缀核验",orig),("扩展正式回放",dense))])
    out.extend(["特征因果时间点、状态更新公式、分组验证和复跑命令见同目录的源码 README。"
                "完整论文对照见 RELATED_WORK.md。","",
                "## 表一 · 预测消融",""])
    ablation(out,result)
    causal_comparison(out,result)
    replay_tables(out,result)
    gpu_costs(out,result)
    focused_report(out,root)
    if online:
        online_tables(out,online)
    else:
        out.extend(["## 真实连续生成","","正式连续生成尚未归档。"])
    ready=conclusions(out,result,online)
    write(root/"state-rule-evidence.json",dict(eligible=ready,
        independent_prompts=[r for r in result["validation"] if r["role"]=="holdout"],
        low_cost_budget=[r for r in result["state_cost_budget"] if r["role"]=="holdout"
                         and r["measured_mean_ms"] is not None]))
    out.extend(["","## 文件与图","",
        "- 输入身份和版本见 [plan-dense.json](plan-dense.json) 与 [manifest.json](results/dense/manifest.json)。",
        "- 分析与复跑见 [实现 README](../../deployment_variants/20261213/gdn_state_aware_mtp/README.md) "
        "与 [论文对照](../../deployment_variants/20261213/gdn_state_aware_mtp/RELATED_WORK.md)。",
        "- 原始特征、逐前缀分支、连续反馈和哈希收据见 [results/dense](results/dense/)。",
        "- 折身份、全量预测、层与头对照、策略选择和配对统计见 [analysis-dense](analysis-dense/)。",
        "- 六张 PDF 和高清 PNG 见 [figures](figures/)。",
        "- 出口状态、原始源码校验和与运行日志见 [ops](ops/) 和 [logs](logs/)。",
    ])
    suffix="" if online else "-replay"
    path=root/f"report{suffix}.md"
    path.write_text("\n".join(out)+"\n")
    print("REPORT",path,"STATE_RULE_EVIDENCE",ready,manifest.get("sglang"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    make(a.root)
