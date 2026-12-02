"""Produce a Chinese status/report from the exact local or server receipts available."""
import csv
from datetime import datetime,timezone,timedelta
from pathlib import Path
from study import ROOT,read

def num(x,n=6):return f"{x:.{n}f}"

def line_table(lines,columns,rows):
    lines+=["","| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|"]
    for row in rows:lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")

def main():
    clock=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M %z")
    t=["# GDN 与 KDA 的 Hadamard 混合精度写回","",f"汇总时间为 {clock}。误差越低越好。下表的误差为每个位置、每个真实层的 out_proj 相对平方误差，先在文档内平均，再对各篇留出文档等权平均。",
       "","校准拟合 4 篇 WikiText，SR 参数选择 2 篇，最终留出 3 篇。每篇按 96 和 160 个 token 取两个固定起点，各看后续 64 步。原题自由生成与固定文本回放的分母分别计算。"]
    for kind,name in (("gdn","Qwen3.5-9B / GDN"),("kda","Ling-3.0-tiny / KDA")):
        base=ROOT/"run"/kind;out=base/"analysis";t+=["","## "+name,""]
        if not (out/"mechanism_summary.json").exists():
            t.append("等待本分支汇总。");continue
        m=read(out/"mechanism_summary.json")
        layouts=["col","row_c"] if kind=="gdn" else ["row_r"]
        names={"col":"保护 V 列","row_c":"保护旋转基底 K 行","row_r":"保护原 K 行"}
        configs=["FP","I8","H8",*[f"H_{x}_16" for x in layouts],"DAMP16"]
        if kind=="kda":configs+=["H_G32_8","H_G32_16","SR_G32_8"]
        rows=[]
        for c in configs:
            def display(stage):
                x=m.get(stage,{}).get("method_means",{}).get(c)
                return num(1000*x,3) if x is not None else "—"
            rows.append((c,display("fixed"),display("replay")))
        line_table(t,["配置","固定驱动 MSE × 1000","真实模型 MSE × 1000"],rows)
        if "replay" in m:
            s=m["replay"];rows=[]
            for l in layouts:
                r=s["random"][l];v=s["method_means"];z=v["H8"];x=r["scored_mse"]
                rows.append((names[l],num(1000*x,3),num(100*(z-x)/z,3)+"%",num(1000*r["mean_mse"],3),
                             num(1000*r["min_mse"],3)+"–"+num(1000*r["max_mse"],3)))
            line_table(t,["H 基底名单","评分名单 MSE × 1000","相对 H 全 INT8 降幅","随机均值 × 1000","三组随机范围 × 1000"],rows)
            for l in layouts:
                r=s["interaction"][l]
                t.append(f"- {names[l]}在无旋转和有旋转时分别减少 {num(r['off_gain'])}、{num(r['on_gain'])} 的真实模型相对平方误差，二者增益差为 {num(r['gain_difference'])}。")
            if kind=="gdn":
                for c in s["comparisons"]:
                    if (c["reference"],c["method"]) in (("H_row_c_16","H_col_16"),("H_row_c_15","H_col_16"),("H_row_c_16","H_col_17")):
                        t.append(f"- {c['method']} 相对 {c['reference']} 的误差降幅为 {num(c['relative_reduction_pct'],3)}%，在 {c['documents_with_lower_error']}/{c['documents']} 篇留出文档上误差更低。")
            else:
                for c in s["comparisons"]:
                    if c["reference"]=="DAMP16" and c["method"] in ("H_row_r_16","H_G32_16") or (c["reference"],c["method"])==("SR_G32_8","H_G32_8"):
                        t.append(f"- {c['method']} 相对 {c['reference']} 的误差降幅为 {num(c['relative_reduction_pct'],3)}%。负值表示误差增大。两者同用 G32 时匹配量化器与预算，各自重新校准名单。")
        if kind=="kda":
            t+=["","Ling 的 HF 参考在不同冷启动进程间有可测漂移。首次留出文档在 96 token 锚点最早相异的是逻辑层 10 的 state，同进程两次独立 FP 分支的读出逐元素一致。留出误差统一基于该进程同一份 FP 锚点和缓存。另一次早期 SGLang 启动继承了终端的 GPU 0 环境，模型加载时显存不足，未产生样本。正式运行器已显式绑定物理 GPU 1 并核验 UUID。"]
        if (out/"residual_summary.json").exists():
            rows=[]
            for b,v in read(out/"residual_summary.json").items():
                rows.append((b,num(v["residual_total_sse"]),num(100*v["top16_K_fraction"],3)+"%",num(100*v["top16_V_fraction"],3)+"%"))
            line_table(t,["计算坐标","每 head 平均残差平方和","Top-16 K 行占比","Top-16 V 列占比"],rows)
        if (out/"persistent_bytes.csv").exists():
            with (out/"persistent_bytes.csv").open() as f: byte_rows=list(csv.DictReader(f))
            rows=[(r["layout"],r["protected"],r["int8_bytes"],r["high_fp16_bytes"],r["scale_bytes"],r["per_layer_bytes"],
                r["whole_recurrent_model_bytes"],num(float(r["bpv"]),3)) for r in byte_rows if int(r["protected"]) in (15,16,17)]
            line_table(t,["布局","FP16 个数","每层 INT8 B","每层 FP16 B","每层 scale B","每请求每层 B","每请求全模型 B","bits/value"],rows)
            t.append("表中每请求额外索引和 tensor storage padding 均为 0。分区索引在模型内共享。测得的单步分配峰值、包含结果张量的计算范围、完整物理 shape 和 dtype 见 codec_cuda.json。普通注意力 KV、卷积缓存和权重另计。")
        if (out/"formal_summary.json").exists():
            v=read(out/"formal_summary.json");rows=[]
            for arm,rec in sorted(v.get("historical_panel",{}).items()):
                rate="—" if rec["observed_rate"] is None else num(100*rec["observed_rate"],3)+"%"
                rows.append((arm,f"{rec['completed']}/{rec['target']}",rec["correct"],rate))
            if rows:line_table(t,["历史种子上的本轮配置","已评分 / 目标","答对","已评分部分正确率"],rows)
            t.append(f"此份评分汇总收录 {v['validated_outputs']} 条完整自由生成记录，已独立评分 {v['scored_outputs']} 条。题目×种子×配置的明细在 analysis/formal_samples.csv，按题聚类的配对统计在 analysis/formal_summary.json。")
            csvpath=out/"question_readout_and_rescue.csv"
            if not csvpath.exists() or csvpath.stat().st_size==0:
                t.append("当前还没有同题读出与正确性都齐备的配对记录，答题救回和退化的对应关系待验证。")
    fast=ROOT/"run/gdn_sglang"
    if (fast/"qualification/actual_layer_checks.json").exists():
        bench=read(fast/"qualification/sglang_speed.json")
        t+=["","## Qwen 的 SGLang 正式生成","","下表在物理 GPU 0 的同一张 RTX 4090 上测得。两种后端使用同一段留出文本、96 个 prompt token 和同一采样函数。预热 8 个解码步后，对 96 个固定 token 计时。单位为输出 token/秒。"]
        rows=[(label,num(item["hf_tokens_per_second"],3),num(item["tokens_per_second"],3),num(item["hf_speedup"],3))
              for label,item in bench["methods"].items()]
        line_table(t,["配置","Transformers","SGLang","倍速"],rows)
        audit=read(fast/"qualification/actual_layer_checks.json")
        checked=sum(m["exact_compact_writes"] for m in audit["methods"].values())
        t.append(f"真实输入上的 {checked} 次分区写回得到的 INT8 编码、FP16 值和 FP32 scale 均与参考编码逐字节一致。最大状态相对 L2 误差为 {max(m['max_state_relative_l2'] for m in audit['methods'].values()):.3e}。")
        t.append("Qwen 正式比较在本节的 SGLang 端点内配对。前文 run/gdn 的留出实验和先导生成使用 Transformers。两个后端的浮点 logits 有差异。")
        stats=fast/"analysis/formal_summary.json"
        if stats.is_file():
            e=read(stats)
            t.append(f"本次汇总时 SGLang 队列已有 {e['scored_outputs']} 条完整评分，总目标为 480 条。")
            rs=[(k,v["completed"],v["correct"],num(100*v["observed_rate"],3)+"%")
                for k,v in e["historical_panel"].items() if v["observed_rate"] is not None]
            if rs:line_table(t,["配置","已评分","答对","当前正确率"],rs)
    t+=["","## 历史协议与文件","","Qwen 旧 Canonical60 的 FP、Native、K-H 得分依次为 52/60、18/60、41/60。旧 frozen-state 相对误差中位降幅为 GDN 42.665%、KDA 32.725%。这些是既有实验。新配对共享相同的 prompt 末态写回时机。历史数值无法剥离运行时、prefill、量化存储和采样路径的差异。",
        "","Ling 的 DAMP v2 复现使用真实逐 K 衰减、H=256、SR、V 侧 G32、FP32 scales 和 FP16 K 行。本文的 WikiText 文档、位置与 SR 指数候选网格已在 README 说明。量化粒度或实际字节数不同的比较只代表整套配置。","",
        "复现命令、数据路径、数学定义和实际运行入口见 [README](README.md)。"]
    (ROOT/"实验结果.md").write_text("\n".join(t)+"\n")

if __name__=="__main__":main()
