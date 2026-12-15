"""Build the Chinese report from audited records only."""
from prepare import *
from plan import write
from systemS import statistics
from chartsS import charts
from pathlib import Path
import numpy as np,pandas as pd,sys,shutil
F=Path('fit/selection');dest=Path('report');tables=dest/'selection'
def frame(f):return pd.read_csv(f)
def render(df,cols):
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.3f}'
        return str(x)
    names=list(cols)
    return '\n'.join(['| '+' | '.join(cols.values())+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(fmt,line))+' |' for line in df[names].itertuples(index=False,name=None)])
def main():
    assert read(dest/'test/audit.json')['requests']==read(Path('fit/freeze.json'))['expected']
    statistics(['costsR','fastprice','checkdevS0','checkdevS1','checkfinalS0','checkfinalS1'])
    charts()
    for label in ['M1','M1-reference','selection-M2','selection-M2-residual','selection-M3','selection-M4','selection-M6']:
        shutil.copy2('analysis/'+label+'.csv',tables/(label.replace('selection-','')+'.csv'))
    src=read(F/'origin.json');sel=read(F/'shortlist.json');freeze=read(Path('fit/freeze.json'))
    a=read(Path('analysis/selection-coverage.json'))
    tr=frame(tables/'T2.csv')
    diag=frame(tables/'T8.csv')
    stats=frame(dest/'test/T1.csv')
    paired=frame(dest/'test/paired.csv')
    p0=frame(tables/'M2-residual.csv')
    high=frame(tables/'T6.csv')
    M=frame(tables/'M6.csv')
    cand=freeze['best_nonregret']
    variants=sel['methods']
    correct=variants[cand]
    v4=['v4draft','v4history',cand,'v4regret']
    x=paired[(paired.subset=='all')&(paired.method.isin([cand,'v4regret']))&paired.base.isin(['v3','v4draft','static','v4history','svip-opt','dloop-full','dloop'])]
    cols={'group':'输入','method':'方法','prompts':'题数','n':'请求','tok_s':'解码 tok/s','end_tok_s':'端到端 tok/s','ttft':'首包秒','total_s':'整题秒','k':'提议/轮','L':'接受/轮','N':'提交/轮','wall_ms':'毫秒/轮'}
    report=['# Utility-v4 目标验证反馈能提高原生 MTP 吞吐吗？',
       f'两张普通 RTX 4090，Qwen3.5-9B，TP1，单请求。开发集各 16 题、两次交叉换卡。独立确认使用 8K {freeze["n"]["speed8"]} 题、32K {freeze["n"]["speed32"]} 题，每题三次、同题同轮同卡，实际完成 {freeze["expected"]} 次。根据预先登记的条件，本次每档独立题数为 {freeze["max_size"]}。测试清单来自 panel2，已剔除 V3 测试中接触的 33 道题。',
       '## 真实在线结果',
       f'v4draft 仅用当前草稿，v4history 加历史接受长度，{cand} 使用 {correct}，v4regret 为相同输入的损失加权版。共享 {sel["rule"]} 停止规则。每次只决定停止或再生成一枚，15 枚后直接验证。svip-opt、dloop 和 dloop-full 是原生 MTP 上的门控适配。未加载 DLoop 训练头。',render(stats,cols),
       '按所有请求首个非空流式包之后的输出总量除以总解码墙钟时间。端到端列包含 prefill。自然 EOS 或 4096 枚上限。计时不含启动、捕图、预热和分项探针。普通解码不适用的投机指标留空。详细输出和峰值见 test/requests.csv、test/T1.csv。每轮写回采用 FP32 ReplaySSM 32 槽，目标验证与草稿延伸均使用完整历史和 32 路分组 Split-KV，权重及 KV 为 BF16。',
       '## 配对差异',
       '百分数是两种方法的总吞吐之比减一。每次把同一题的不同重复整体抽样，10,000 次。显著性使用题内整体换位，按全样本的全部 V4 对照做 Holm 校正。所有自然生成结果均保留，输出相同子集、分卡、重复轮次和题型在 test/paired.csv 及 T10.csv。首处分叉以当前草稿对照为锚，保留 token ID。',render(x,{'group':'输入','method':'候选','base':'对照','delta_pct':'差异 %','lo':'下界','hi':'上界','median':'题中位数','wins':'胜题','holm':'校正 p'}),
       '## 同前缀机制与算法',
       f'训练提示 {a["prompts"]} 道，连续轮 {a["rounds"]}，合法候选 {a["legal_pairs"]}，严格标签 {a["full_labels"]}，其中具有逐宽度实际计时 {a["timed"]}。排除 {a["removed"]}。旧 14 道题的目标候选 Top-2 由原始分数和分差恢复，缺补发位置绝对 logits。每 8 轮抽 1 次，后续每 16 轮抽 1 次，均额外抽初始轮。每份 fork 恢复状态、后缀 KV、位置和输入，分支不计在线吞吐。',
       '目标只在首次拒绝及之前的合法上下文给候选打分。全接受只能说明至少接受 k 枚。标签 15 是右删失类，表中均值截至 15。自然终止与宽度不一致的标签排除并留档。按照原题分四折。全局匹配表用按深度和置信度分箱的频率，向合并置信度分箱收缩 24 个观测。训练折的每条输入再排除本题，动态统计只用该轮之前的反馈。',
       'M1 复用历史 2,852 个严格前缀，按最佳固定速度计价。',render(frame(tables/'M1-reference.csv'),{'length':'输入','n':'前缀','best_fixed':'固定 k','fixed_tps':'固定吞吐','oracle_tps':'事后上限','long_pct':'长档占比 %','contribution_pct':'收益贡献 %','stop_after_first_bad':'首错即停'}),
       'M2 用前四轮合法候选的平均绝对对数概率差。以训练折三分位数分组，控制当前置信度、深度、任务和位置。first 为首枚，withF1 再控制接受历史，within 再做题内去均值。区间未包含重新训练的波动。',render(p0[(p0.target=='capped_L')&p0.scope.str.startswith('first')],{'group':'档','scope':'控制','n':'前缀','r':'残差相关','lo':'下界','hi':'上界'}),
       '按题等权的袋外预测误差差值，负数表示改善。对照 B 为接受历史。没有提取未提交错误路径的目标反馈。',render(M[(M.model.isin(['D','F','H',correct]))&(M.base=='B')&(M.metric=='brier')],{'group':'档','model':'特征','prompts':'题数','delta':'Brier 差','lo':'下界','hi':'上界','wins':'胜题'}),
       'T2 的 NLL、MAE 与 Brier 使用所有严格样本，Brier 为 15 个存活概率的平均平方误差。吞吐只用实测全宽子集，另计分段增量、判断和反馈的实测成本估计，属于离线回放。T9 的 Oracle 可以事后看各档结果。',render(tr[tr.model.isin(['A','B','C','D','E','F','G','H',correct,correct+'-multi-regret','permuted','swap','matched'])],{'group':'档','model':'特征','mae':'MAE','nll':'NLL','brier':'Brier','ece':'ECE','auc':'AUROC','pr':'AUPRC','recall8':'长档保留','paired_tok_s':'回放 tok/s'}),
       'A 为当前草稿，B 加接受历史，C 加上轮目标置信信息，D 加逐位置分歧，E 加高置信错误，F 加校准残差，G 合并除 C 外信息，H 使用全部信息。permuted 对入选反馈族做请求内历史排列，swap 在同折、同长度、同任务、同深度内用概率与位置最近的异题作对照，缺匹配时将反馈置零。matched 用当前草稿的固定变换匹配参数量。三个对照对应四折筛选入围项 '+src['selected']+'。训练按前缀加权，推断统计同时给题等权结果。',
       '每个停止点只比较当前及以后合法动作。用于收益加权的效用是实际提交数减训练折速度乘以实测秒数。样本权重包含停止遗憾和内层交叉拟合继续策略的实际效用差，各截到 6 后乘 0.35。没有计时的前缀只贡献分类损失。切换与预测的共同沉没成本不重复计入。',
       '## 系统成本',
       'T8 把独立探针和正式吞吐分开。native_decision 只读取一次真实动作，native_feedback 按多次重放摊销，包含自验证输出缓冲区的设备内拷贝。其他探针有事件开销，各组件存在嵌套，不能直接相加。在线真实路径没有未选深度的反事实标签，错失数量只可在离线子集测量。',render(diag[(diag.tag=='checkfinalS0')&(diag.measure=='wall_us')&diag.component.isin(['native_decision','native_feedback'])],{'group':'档','method':'模型','component':'项','mean':'均值 µs','median':'中位 µs','P95':'P95 µs'}),
       '## 证据范围与判断']
    for g in DATASETS:
        def stat(m):return stats[(stats.method==m)&(stats.group==g)].iloc[0]
        def val(m):return tr[(tr.model==m)&(tr.group==g)].iloc[0]
        def hh(m):return high[(high.method==m)&(high.group==g)&(high.conf==.95)].iloc[0]
        selrows=paired[(paired.group==g)&(paired.method=='v4regret')&(paired.subset=='all')]
        report.append(f'### {g}')
        report.append(f'当前草稿特征的预测 MAE 为 {val("A").mae:.3f}，加最后目标不确定性后为 {val("C").mae:.3f}。仅接受历史、仅动态残差和入选组合的 Brier 分别为 {val("B").brier:.3f}、{val("F").brier:.3f}、{val(correct).brier:.3f}。高置信错误共 {int(hh("B").errors)}/{int(hh("B").n)}。以 0.95 为界，接受历史与入选反馈的 AUPRC 分别为 {hh("B").pr:.3f}、{hh(correct).pr:.3f}。')
        report.append(f'入选模型与损失加权模型的长档保留率为 {val(correct).recall8:.3f}、{val(correct+"-multi-regret").recall8:.3f}。真实在线每轮提交分别为 {stat(cand).N:.3f}、{stat("v4regret").N:.3f}，总吞吐为 {stat(cand).tok_s:.3f}、{stat("v4regret").tok_s:.3f} tok/s。')
        plus=selrows[(selrows.lo>0)&(selrows.holm<.05)].base.tolist()
        report.append('收益损失加权候选显著领先的对照为 '+('、'.join(plus) if plus else '无')+'。胜负依据同时要求 95% 下界大于 0 且 Holm 校正后 p 小于 0.05。未检出差异不代表等价。')
    report.append('旧的不确定性特征只描述一个位置，不能直接分辨目标与草稿对同一个候选的判断。其增量不足的原因仍属解释假设。历史分歧的条件关联、折外预测改进、独立在线提速是三个不同层面的证据。是否移植 KDA 应以两档都超过强基线为准。全部结果只适用于当前 Qwen3.5-9B、两张 4090 和该类提示，不能推断跨模型通用收益。')
    report.append('## 文件索引\n\n- [开发集](dev/T1.csv) · [正式表](test/T1.csv) · [配对区间](test/paired.csv) · [逐请求记录](test/requests.csv)\n- [M1–M6 和 T2–T9](selection/) · [绘图数据和图片](selection/figures/) · [运行协议](../PROTOCOL_REVISED.md)\n- [资格与恢复说明](../REPRODUCE.md) · [冻结配置](../fit/freeze.json) · [选择器](../fit/selection/shortlist.json)')
    (dest/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('report ready',len(report))
if __name__=='__main__':main()
