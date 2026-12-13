"""Render paper tables from sealed prediction, profiling and online results."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from online_early import FORMAL
from policy_early import GROUPS
from prepare import read


LABEL={"speed8":"8K","speed32":"32K","ar":"普通解码","fixed3":"固定 3","fixed4":"固定 4",
       "fixed5":"固定 5","fixed6":"固定 6","fixed7":"固定 7","hibana":"Hibana 式",
       "svip":"SVIP eager","svip-opt":"SVIP 分段","dloop":"DLoop 3/6","single":"最佳单次",
       "interval":"最佳固定间隔","uncertain":"不确定性间隔","utility":"成本感知间隔","oracle":"同前缀 oracle"}
TREND={"rising":"持续上升","steady":"基本稳定","falling":"持续下降","sharp-drop":"突然下降",
       "down-up":"先降后升","up-down":"先升后降"}
COLS=("auroc","auprc","bce","brier","ece")


def fmt(v):
    if v is None:
        return "—"
    return f"{v:.3f}" if isinstance(v,(float,np.floating)) else str(v)


def ci(row,scale=1):
    if not row or row["value"] is None:
        return "—"
    lo,hi=row["ci95"]
    mid=fmt(row["value"]*scale)
    return mid if lo is None else f"{mid} [{fmt(lo*scale)}, {fmt(hi*scale)}]"


def md(columns,rows):
    def mk(values):
        return "| "+" | ".join(fmt(v) for v in values)+" |"
    return "\n".join((mk(columns),mk(["---"]*len(columns)),*(mk(row) for row in rows)))+"\n"


def maybe(path):
    return read(path) if path.exists() else {}


def t_information(group,role,info,marginal):
    first=[r for r in info["prediction"] if r["group"]==group and r["role"]==role and r["family"]=="base"]
    second=[r for r in info["marginal"] if r["group"]==group and r["role"]==role and r["kind"]=="additional-observation"]
    mat={(r["m"],r["label"]):r["metrics"] for r in first}
    add={(r["m"],r["label"]):r["metrics"] for r in second}
    tables=[md(["观察数","Y4 AUROC","Y5 AUROC","Y6 AUROC","Y7 AUROC"],[
        [m,*(ci(mat.get((m,f"Y{j}"),{}).get("auroc")) for j in range(4,8))] for m in range(7)])]
    tables.append("每格用三个训练 seed 的指标均值和按题 95% 区间。同一标签的各行使用同一批前缀。")
    tables.append(md(["观察数","未来标签","前缀","阳性",*COLS],[
        [r["m"],r["label"],r["prefixes"],r["positive"],*(ci(r["metrics"][k]) for k in COLS)] for r in first]))
    common=info.get("common_targets",{}).get(role+"/"+group,[])
    if common:
        tables.append("统一使用 Y4–Y7 时的四标签宏平均")
        tables.append(md(["观察数",*COLS],[[r["m"],*(ci(r["metrics"][k]) for k in COLS)] for r in common]))
    tables.append("### 表 2　新增观察的损失改善")
    time=marginal.get(group,{}).get("actual_checks",{})
    gainrows=[]
    for m in range(1,7):
        delta=(time[str(m)]-time.get(str(m-1),0))*1000 if str(m) in time else None
        rewards=info.get("reward",{}).get(role+"/"+group,{}).get(str(m),{})
        gainrows.append([m,*(ci(add.get((m,f"Y{j}"),{}).get("bce")) for j in range(5,8)),
                        delta,ci(rewards.get("net"))])
    tables.append(md(["新观察位置","Y5 ΔBCE","Y6 ΔBCE","Y7 ΔBCE","新增检查 ms","净收益 token 当量"],gainrows))
    tables.append("ΔBCE 为正表示新增信号降低损失。净收益采用固定共同动作及开发集估计的每秒 token 率。")
    tables.append(md(["位置","未来标签",*(f"Δ{k}" for k in COLS)],[
        [r["m"],r["label"],*(ci(r["metrics"][k]) for k in COLS)] for r in second]))
    return tables


def t_trends(r,group,info):
    lines=info["trends"].get(r+"/"+group,[])
    all_metrics=[v for v in info["prediction"] if v["role"]==r and v["group"]==group and v["m"]==3 and v["family"]!="base"]
    names=sorted({v["family"] for v in all_metrics})
    headers=["趋势","原始数","匹配数","Y4","Y5","Y6","Y7","事后最优 k"]
    tables=[md(headers,[[TREND[e["trend"]],e["total"],e["matched"],
        *(ci(e.get("y",{}).get(f"Y{j}")) for j in range(4,8)),ci(e.get("k"))] for e in lines])]
    tables.append("比较组须在另一道提示找到相近的平稳前缀。平稳行给全组参考。各组与各自匹配平稳前缀的配对差值见原始 JSON。")
    choices={(o["family"],o["label"]):o["metrics"] for o in all_metrics}
    tables.append(md(["m=3 特征","Y4 AUROC","Y5 AUROC","Y6 AUROC","Y7 AUROC","Y7 BCE"],[
        [n,*(ci(choices.get((n,f"Y{s}"),{}).get("auroc")) for s in range(4,8)),
                  ci(choices.get((n,"Y7"),{}).get("bce"))] for n in names]))
    convergence=info["survival"].get(r+"/"+group,[])
    tables.append(md(["候选位置","全部接受数","前序通过数","连续接受","条件接受"],[
        [e["position"],e["all_pass"],e["previous_pass"],ci(e["survival"]),ci(e["conditional"])] for e in convergence]))
    return tables


def t_offline(result,role,cfg):
    data=result.get(role,{})
    if not data:
        return []
    methods={g:data[g]["methods"] for g in GROUPS}
    common=[f"S{m}" for m in range(1,7)]+[f"common-S{m}" for m in range(1,6)]
    common.extend(f"S{m}-{space}" for m in range(1,4) for space in ("357","36"))
    rows=[]
    for m in common:
        row=[m]
        for group in GROUPS:
            v=methods[group][m]
            row.extend((v["k"],v["committed"],v["overhead_ms"],v["net"]))
        rows.append(row)
    lines=["## 表 4　同前缀单次决策",md(["策略",*(f"{LABEL[g]} {k}" for g in GROUPS
         for k in ("平均 k","提交/轮","额外 ms","净 tok/s"))],rows)]
    for group in GROUPS:
        if group in cfg.get("groups",{}):
            v=cfg["groups"][group]
            lines.append(f"{LABEL[group]} 在开发集冻结单次观察位置 m={v['m']}，固定间隔 b={v['interval']}。")
        lines.append(f"### 表 5　{LABEL[group]} 自适应决策策略")
        sel=[*FORMAL,"interval1","interval2","interval3","interval4","oracle"]
        lines.append(md(["方法","平均 k","接受/轮","提交/轮","检查/轮","分段草稿步","提前停","无效草稿",
                "额外 ms","净 tok/s","Oracle 收益捕获率"],[
            [LABEL.get(m,m),v["k"],v["accepted"],v["committed"],v["calls"],v["mean_burst"],
             v["early_stop"],v["discarded"],v["overhead_ms"],
             ci(dict(value=v["net"],ci95=v["ci95"])),v["oracle_capture"]]
            for m in sel if (v:=methods[group].get(m)) is not None]))
    return lines


def t_recall(result):
    if "recall" not in result and "historical" not in result:
        return []
    rows=[]
    for scope,title in (("historical","历史复核"),("recall","前次测试复核")):
        for g,v in result.get(scope,{}).items():
            m=v["methods"]
            m3=m["single"]
            rows.append([title,LABEL[g],m3["prompts"],m3["n"],LABEL[v["fixed"]],m[v["fixed"]]["net"],
                         m3["net"],m["svip-opt"]["net"],m["dloop"]["net"],m["hibana"]["net"]])
    return ["## 历史复核",md(["样本","输入","提示","前缀","最佳固定","固定 tok/s","单次 tok/s",
                               "SVIP 分段 tok/s","DLoop 3/6 tok/s","Hibana 式 tok/s"],rows),
            "这些数字用冻结后的新策略和已有同前缀 GPU 收据复算。前次测试复核使用此前已查看的每档 16 道题。"]


def t_generation_stages(groups):
    if not groups:
        return []
    labels=("前段","中段","后段")
    rows=[]
    changes=[]
    for g,table in groups.items():
        for stage in table["rows"]:
            v=stage["tok_s"]
            best=max((f"S{m}" for m in range(1,7)),key=lambda m:v[m]["value"])
            gains=stage["vs_interval_pct"]
            rows.append([LABEL[g],labels[stage["stage"]-1],stage["prompts"],stage["prefixes"],best,
                         ci(v[best]),ci(v["S3"]),ci(v["interval"]),
                         ci(gains["uncertain"]),ci(gains["utility"])])
        diff=table["difference_late_minus_early"]
        changes.append([LABEL[g],ci(diff["uncertain"]),ci(diff["utility"])])
    return ["### 参考生成轨迹中的决策时机",
            "按每道题参考轨迹的完整输出长度划分三段。策略及阈值沿用开发集冻结值，最快单次点用于事后描述。",
            md(["输入","生成段","题数","前缀","最快单次","净 tok/s","S3 净 tok/s","固定间隔净 tok/s",
                "不确定性相对固定 %","成本感知相对固定 %"],rows),
            md(["输入","不确定性后段增益减前段增益，百分点","成本感知后段增益减前段增益，百分点"],changes)]


def t_overhead(profile):
    lines=[]
    for group,v in profile.items():
        main=v["gpu_and_cpu"]
        diag=v.get("diagnostic_gpu_and_cpu",{})
        lines.append(f"### {LABEL[group]}，{v['n']} 组强制逐轮配对")
        lines.append(md(["执行方式","草稿 Graph 覆盖","特征 GPU ms","预测 GPU ms","标量等待 wall ms","整轮 wall ms"],[
            [m,0 if m in "BG" else 1,1000*diag[m+"feature"] if m+"feature" in diag else None,
             1000*diag[m+"decision"] if m+"decision" in diag else None,
             1000*main[m+"wait"],1000*main[m+"wall"]] for m in "ABCDEFGH"]))
        lines.append(md(["同前缀增量","配对中位数 ms"],[(m,1000*t) for m,t in v["paired_deltas"].items()]))
    return lines


def t_trace(trace):
    table=trace.get("summary",{})
    if not table:
        return []
    lines=["### 独立 Nsight 时间线",md(
        ["输入与方法","可关联轮数","GPU kernel 累计 ms","GPU 活跃并集 ms","GPU 区间内部空闲 ms",
         "Graph GPU 活跃 ms","Graph CPU 提交 ms","标量读取 CPU ms"],
        [[name,v["rounds"],v["kernel_ms"],v["gpu_busy_ms"],v["gpu_idle_ms"],v["graph_gpu_busy_ms"],
          v["host_graph_launch_ms"],v["cpu_scalar_span_ms"]] for name,v in table.items()]),
        "内核累计时间可能含重叠。GPU 空闲基于本轮已识别活动从首个到最后一个的区间，表内各列不相加。"
        "独立探针还可能看到没有输出的终止轮。"]
    for group,n in trace.get("svip_same_trajectory",{}).items():
        a,b=(table.get(group+"/"+m,{}) for m in ("svip","svip-opt"))
        if a and b and n["same_output"] and n["matched_rounds"]==n["eager_rounds"]==n["graph_rounds"]:
            lines.append(f"{LABEL[group]} 的 SVIP 两种路径有 {n['matched_rounds']} 轮候选与提交一致。"
                         f"内核时间中位数为 {a['kernel_ms']:.3f} 与 {b['kernel_ms']:.3f} ms，"
                         f"GPU 空档为 {a['gpu_idle_ms']:.3f} 与 {b['gpu_idle_ms']:.3f} ms。")
    return lines


def t_online(data):
    parts=[]
    t=data.get("table",{}).get("primary",{})
    if not t:
        return parts
    for g,e in t.items():
        parts.append(f"### 表 7　{LABEL[g]} 真实在线吞吐")
        cells=[]
        ends=[]
        for m in ("ar",*FORMAL):
            r=e["methods"][m]
            if not r:
                continue
            pair=r.get("paired",{})
            vs=lambda k:pair.get(k,{}).get("all",{}).get("total_ratio")
            same=pair.get("fixed",{}).get("same-output",{})
            cells.append([LABEL[m],r["requests"],ci(r["decode"]),r.get("mean_k"),r.get("accepted"),
                r.get("committed"),r.get("round_ms"),r.get("decisions"),r.get("graph"),vs("fixed"),vs("dynamic"),
                same.get("pairs"),same.get("total_ratio")])
            ends.append([LABEL[m],r["ttft"],r["tpot_ms"],r["decode"]["value"],r["end_to_end"]["value"],
                r["elapsed"],r["output_length"],r["eos"]/r["requests"],r["peak_gib"]])
        parts.append(md(["方法","请求数","tok/s [95%]","平均 k","接受/轮","提交/轮","wall ms/轮","检查/轮",
            "草稿 Graph","相对最快固定","相对最快动态","同输出配对","同输出倍数"],cells))
        parts.append(f"### 表 8　{LABEL[g]} 真实端到端性能")
        parts.append(md(["方法","TTFT 秒","TPOT ms","纯解码 tok/s","含 prefill tok/s","整题秒",
            "输出数","EOS 比例","PyTorch 峰值 GiB"],ends))
        f=e.get("fixed")
        d=e.get("dynamic")
        parts.append(f"同面板实测固定参考为 {LABEL.get(f,f) or '—'}，动态参考为 {LABEL.get(d,d) or '—'}。")
    parts.append("显存列汇总各组的 PyTorch 已分配显存峰值。各阶段另存整卡显存采样。")
    parts.append("### 在线同题同轮配对")
    comparisons=[]
    panels={"primary":"主面板","confirmation":"确认面板","combined":"合并"}
    for panel,groups in data.get("table",{}).items():
        for g,e in groups.items():
            for method in ("single","uncertain","utility","svip-opt"):
                pairs=e["methods"].get(method,{}).get("paired",{})
                refs=("svip",) if method=="svip-opt" else ("fixed","dynamic","ar","svip-opt","dloop","hibana","interval")
                for ref in refs:
                    resolved=e.get(ref) if ref in ("fixed","dynamic") else ref
                    for subset,label in (("all","全部"),("same-output","同输出"),
                                         ("same-output-and-depth","同输出同轮深度")):
                        v=pairs.get(ref,{}).get(subset,{})
                        if not v.get("pairs"):
                            continue
                        comparisons.append([panels[panel],LABEL[g],LABEL[method],LABEL.get(resolved,resolved),
                            label,v["prompts"],v["pairs"],
                            ci(dict(value=v["total_ratio"],ci95=v["total_ratio_ci95"])),v["prompt_median"],
                            v["elapsed_median"],v["length_delta"]])
    if comparisons:
        parts.append(md(["面板","输入","方法","对照","子集","题数","配对数","总解码吞吐比",
            "题级吞吐比中位数","整题耗时比中位数","平均输出 token 差"],comparisons))
        parts.append("同输出同轮深度的 SVIP 对照还要求每轮起止位置、草稿数和接受数一致。")
    return parts


def t_depth(depth,cap,online):
    if not cap and not depth:
        return []
    out=["## 深度上限与 ReplaySSM 槽数"]
    if cap:
        out.append(md(["输入","开发前缀","k=7 全接受","Oracle 选 7","高置信前缀","其中 k=7 全接受"],
            [[LABEL[g],v["prefixes"],v["full7"],v["oracle7"],v["high"],v["high_full7"]] for g,v in cap.items()]))
        out.append("高置信度定义为前三枚的概率乘积至少 0.950。")
    for group,table in depth.get("by_length",{}).items():
        out.append(f"### {LABEL[group]} 同前缀深度扫描")
        for ring in ("16","32"):
            if ring not in table:
                continue
            rows=[r for r in table[ring]["fixed"] if r]
            out.append(md(["槽数","k","前缀","题目","平均提交","全接受率","GPU 区间 ms","wall ms","tok/s"],
                [[ring,x["k"],x["prefixes"],x["prompts"],x["submit"],x["all_accept"],x["gpu_ms"],
                  x["wall_ms"],ci(dict(value=x["tok_s"],ci95=x["ci95"]))] for x in rows]))
            if ring=="16":
                for name,label in (("reject-within-2","第二枚或更早被拒"),("all-7","前七枚全接受")):
                    cells=[v for v in table[ring].get(name,[]) if v]
                    if cells:
                        out.append(f"{label}的开发前缀，{cells[0]['prefixes']} 个")
                        out.append(md(["k","提交/轮","wall ms/轮","tok/s"],
                                      [[v["k"],v["submit"],v["wall_ms"],v["tok_s"]] for v in cells]))
            change=table[ring].get("best_wider_comparison")
            if change:
                out.append(f"W32 共同前缀中，k>7 最快档 k={change['candidate']} 相对 k≤7 最快档 "
                           f"k={change['reference']} 的描述性吞吐变化为 {ci(change)}%。"
                           f"覆盖 {change['prompts']} 题、{change['prefixes']} 个前缀，两档均在这批开发前缀中选出。")
        if table.get("matched"):
            out.append(md(["同一 k","共同前缀","候选相同","输出相同","W16 wall ms","W32 wall ms"],
                [[x["k"],x["prefixes"],x["same_candidates"],x["same_output"],
                  x["w16"]["wall_ms"] if x["w16"] else None,x["w32"]["wall_ms"] if x["w32"] else None]
                 for x in table["matched"]]))
        extra=table.get("32",{}).get("dloop",{})
        if extra:
            out.append(f"DLoop 3/6/9/12 在同前缀 W32 成本模型中的吞吐为 {ci(dict(value=extra['tok_s'],ci95=extra['ci95']))} tok/s。")
    further=online.get("wide_probe",{})
    if further:
        out.append("### W32 的独立 DLoop 3/6/9/12 在线试验")
        out.append(md(["输入","参照","参照实测 tok/s","同题轮数","DLoop / 参照"],
            [[LABEL[g],m,v["absolute"]["decode"]["value"],v["paired"]["all"]["pairs"],
              v["paired"]["all"].get("total_ratio")] for g,rows in further["groups"].items() for m,v in rows.items()]))
        out.append("同一硬件、每档八道新题。所有 W32 组使用相同的槽容量保护，W16 主表的分母保持独立。")
    return out


def conclusion(info,offline,online,controller,depth,role):
    lines=[]
    for g in GROUPS:
        group=LABEL[g]
        rows=[x for x in info["prediction"] if x["group"]==g and x["role"]==role and x["family"]=="base"]
        if not rows:
            continue
        b={(r["m"],r["label"]):r["metrics"]["bce"]["value"] for r in rows}
        common=[np.mean([b[m,f"Y{j}"] for j in range(4,8)]) for m in range(4)]
        far=[b[m,"Y7"] for m in range(7)]
        def sufficient(rows):
            gain=rows[0]-min(rows)
            return next(i for i,v in enumerate(rows) if rows[0]-v>=.95*gain) if gain>0 else 0
        strongest=max(range(1,7),key=lambda m:far[m-1]-far[m])
        lines.append(f"- **{group} 的观察长度及边际收益。** 共用 Y4–Y7 时，达到本观察范围 95% BCE "
            f"改善的最早位置是 m={sufficient(common)}。单独看 Y7 是 m={sufficient(far)}。Y7 最大单步 "
            f"BCE 改善发生在第 {strongest} 枚，大小为 {far[strongest-1]-far[strongest]:.3f}。"
            "此定义用点估计描述。")
        difference=next((r for r in info["marginal"] if r["group"]==g and r["role"]==role
                        and r["kind"]=="change-in-marginal-gain" and r["m"]==5 and r["label"]=="Y7"),None)
        if difference:
            lines.append(f"- **{group} 的边际递减检验。** 第五枚相对第四枚的 Y7 边际 BCE 改善之差为 "
                         f"{ci(difference['metrics']['bce'])}。完整的逐次相邻差值保存在原始 JSON。")
        tr=next((r for r in info["marginal"] if r["group"]==g and r["role"]==role and r["kind"]=="G-vs-F" and r["label"]=="Y7"),None)
        if tr:
            auc=tr["metrics"]["auroc"]
            lo,hi=auc["ci95"]
            word="区间跨过零" if lo is None or lo<=0<=hi else "区间在零的一侧"
            lines.append(f"- **{group} 的置信度趋势。** F 加有序趋势后的 Y7 AUROC 变化为 {ci(auc)}，{word}。")
        d=offline.get(role,{}).get(g,{})
        if d:
            v=d["methods"]
            lines.append(f"- **{group} 的同前缀决策。** 单次策略、SVIP eager、SVIP 分段的净吞吐分别为 "
                f"{v['single']['net']:.3f}、{v['svip']['net']:.3f}、{v['svip-opt']['net']:.3f} tok/s。"
                f"固定间隔、不确定性间隔、成本感知间隔分别为 {v['interval']['net']:.3f}、"
                f"{v['uncertain']['net']:.3f}、{v['utility']['net']:.3f} tok/s。")
            if "paired_pct" in v["uncertain"]:
                lines.append(f"- **{group} 的离线间隔比较。** 相对冻结的固定间隔，不确定性门控的吞吐变化为 "
                    f"{ci(v['uncertain']['paired_pct']['interval'])}%，成本感知方法为 "
                    f"{ci(v['utility']['paired_pct']['interval'])}%。")
        app=online.get("table",{}).get("primary",{}).get(g,{}).get("methods",{})
        if app and app.get("single",{}).get("decode",{}).get("value") is not None:
            pair=app["single"].get("paired",{}).get("fixed",{}).get("all",{})
            if pair.get("total_ratio"):
                lo,hi=pair["total_ratio_ci95"]
                precision=f"，95% 区间 {fmt(lo)}–{fmt(hi)}" if lo is not None else ""
                lines.append(f"- **{group} 的真实在线验证。** 单次策略相对固定参考的同题解码吞吐比为 "
                    f"{pair['total_ratio']:.3f}{precision}，覆盖 {pair['pairs']} 个同题同轮配对。")
            baselines=app["single"].get("paired",{})
            checked=[]
            for ref in ("svip-opt","dloop","hibana","interval"):
                r=baselines.get(ref,{}).get("all",{})
                if "total_ratio" in r:
                    a,b=r["total_ratio_ci95"]
                    checked.append(f"{LABEL[ref]} {r['total_ratio']:.3f} [{fmt(a)}, {fmt(b)}]")
            if checked:
                lines.append(f"- **{group} 的动态基线。** 单次策略的同题倍率依次为 "+"，".join(checked)+"。")
            a=app.get("uncertain",{}).get("paired",{}).get("interval",{}).get("all",{})
            b=app.get("utility",{}).get("paired",{}).get("interval",{}).get("all",{})
            if "total_ratio" in a and "total_ratio" in b:
                lines.append(f"- **{group} 的自适应间隔。** 不确定性门控和成本感知策略相对固定间隔的同题倍率为 "
                             f"{a['total_ratio']:.3f} 和 {b['total_ratio']:.3f}。")
        d=depth.get("by_length",{}).get(g,{}).get("32",{})
        options=[x for x in d.get("fixed",[]) if x]
        if options:
            best=max(options,key=lambda x:x["tok_s"])
            lines.append(f"- **{group} 的深度上限。** 同槽位 W32 探测最快是 k={best['k']}，"
                         f"实测单轮配对吞吐 {best['tok_s']:.3f} tok/s，覆盖 {best['prefixes']} 个前缀。")
    selected=[controller.get("groups",{}).get(g,{}).get("m") for g in GROUPS]
    if None not in selected:
        text="一致" if selected[0]==selected[1] else "随长度变化"
        lines.append(f"- **跨长度决策点。** 开发集冻结的 m 分别为 {selected[0]} 和 {selected[1]}，选择{text}。")
    if not online.get("passed"):
        lines.append("- **在线覆盖。** 表 7、8 以已通过并同步的正式请求计数。缺口留在在线 JSON。")
    else:
        lines.append("- **论文动机。** 比较表 1 的预测收益和表 6、7 的实际成本，可以定量回答"
                     "观察更多草稿能否改善接受率预测，以及这些额外信息能否抵消执行成本。"
                     "这一结论的边界是原生 MTP、单请求和本轮两档输入。")
    return lines


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--development",action="store_true")
    args=p.parse_args()
    root=args.root
    limited=args.development
    sub=root/("development" if limited else "analysis")
    sub.mkdir(exist_ok=True)
    info=read(sub/"information.json")
    controller=maybe(root/"fit"/"decision.json")
    over=maybe(root/"fit"/"overhead.json")
    trace=maybe(root/"analysis"/"trace-results.json")
    depth=maybe(root/"analysis"/"depth-results.json")
    cap=maybe(root/"fit"/"depth-cap.json")
    off=maybe((root/"fit"/"policy-oof.json") if limited else sub/"offline-policy.json")
    if limited:
        off={"development":off} if off else {}
    online={} if limited else maybe(sub/"online-results.json")
    scope="development" if limited else "test"
    archives=maybe(root/"historical"/"offline-policy.json") if limited else off
    parts=["# 原生 MTP 的早期信息与决策时机",
        "Qwen3.5-9B，上海普通 RTX 4090，TP1，batch 1，BF16 KV，FP32 ReplaySSM，原生 MTP。"
        "主研究使用 W16 和完整草稿历史，目标验证及草稿延伸固定 32 路分组 Split-KV。"
        "SPEED-Bench v1.1 的冻结输入使用贪心、自然 EOS 与 4,096-token 输出上限。",
        f"统计范围为 **{'开发集四折预测' if limited else '全新独立提示'}**。区间以题为单位重采样 10,000 次。"
        "离线按前缀回放，在线按真实请求完成的 token 和耗时计。",
        "## 主要判断",*conclusion(info,off,online,controller,depth,scope),
        "## 表 1　不同已观察草稿数的未来接受能力"]
    for g in GROUPS:
        parts.extend((f"### {LABEL[g]}",*t_information(g,scope,info,controller.get("overhead",{}))))
        parts.extend((f"### 表 3　{LABEL[g]} 置信度变化趋势",*t_trends(scope,g,info)))
    parts.extend(t_offline(off,scope,controller))
    if not limited:
        parts.extend(t_generation_stages(info.get("generation_stages",{})))
    parts.extend(t_recall(archives))
    if over:
        parts.extend(("## 表 6　同候选同深度的 CUDA Graph 与决策开销",*t_overhead(over),
            "A 为完整 Graph，B 为关闭草稿 Graph，C 为分段，D 加特征，E 加 GPU 预测，F 加一次标量读取。"
            "G 逐枚在 CPU 决策，H 固定按轨迹在 GPU 计算判断结果。GPU 和 CPU 等待存在重叠，主差值来自干净计时。"))
    parts.extend(t_trace(trace))
    parts.extend(t_online(online))
    parts.extend(t_depth(depth,cap,online))
    if online:
        parts.append(f"正式在线覆盖 {online['completed']} / {online['planned']} 条。图 8 和表 7 的主面板使用先冻结的每档 32 题。"
                     "确认面板及合并统计见在线 JSON，逐题同输出与首次分叉见配对表。")
    parts.extend(("## 数据与复算",
        "逐前缀、逐轮和每次请求收据均保留在独立运行目录。information.json 提供预测和趋势的全部区间。"
        "offline-policy.json 核对同前缀策略，online-results.json 核对正式请求，"
        "depth-results.json 单列物理槽数比较。实验清单、相关工作和复跑命令见源目录 README。"))
    (sub/"REPORT.md").write_text("\n\n".join(parts)+"\n")


if __name__=="__main__":
    main()
