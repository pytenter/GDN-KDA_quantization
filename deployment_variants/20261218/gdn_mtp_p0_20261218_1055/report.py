"""Produce a Chinese offline P0 report from verified aggregate and per-request evidence."""
import csv,json,hashlib,sys,collections
from pathlib import Path
dest=Path(sys.argv[1]);src=dest/'receipts'
rows=lambda name:list(csv.DictReader(open(dest/(name+'.csv'))))
read=lambda name:json.loads((src/(name+'.json')).read_bytes())
def table(headers,seq):
 line=lambda cells:'| '+' | '.join(map(str,cells))+' |'
 return '\n'.join([line(headers),line(['---']*len(headers)),*map(line,seq)])
def group(seq,key='band',value='all'):return [r for r in seq if r[key]==value]
def by(seq,field):return {r[field]:r for r in seq}
for stage,n in [('short',40),('long',16),('panel',512)]:
 p=rows(stage+'_pairs');assert len(p)==n and len({(r['key'],r['method'],r['device'])for r in p})==n
 if stage!='panel':assert all(r['vs_ar_exact']=='True' for r in p)
assert len(read('swapped'))==256
p=rows('panel_pairs');s=by(group(rows('panel_summary')),'method')
m=by(group(rows('speedups')),'ratio')
a=by(group(rows('panel_audit'),'group'),'method')
c=by(group(rows('cross_card'),'group'),'method')
modes=['A1','B','C','D'];methods=['ar','fixed3','linear11','lean11']
assert len({r['key']for r in p})==64
for k,r in s.items():
 assert int(r['cases'])==128 and int(r['prompts'])==64 and int(r['all_cards_exact'])==int(c[k]['match_A1_both'])
 assert int(r['old_both'])==int(c[k]['same_base_both'])
allok=all(int(s[k]['all_cards_exact'])==64 and int(c[k]['across_cards'])==64 for k in modes)
q=lambda items:'、'.join(items)
same=q([f"{k} 为 {s[k]['all_cards_exact']}/64" for k in modes[1:]])
ar=s['A1']; old=ar['old_both']
header=f"""# Qwen3.5-9B 贪心 MTP 的 P0 数值一致性复验

## 四个判断

1. 最早可复现的差异在 `he-speed32-02` 第 0 个 GDN 层的 `in_proj_qkvz`。绝对输入位置 32614、同一快照宽度 3 与 4，归一化输入相同，投影后 12,288 个分量有 3,822 个不同，最大差 0.125，相对 L2 为 0.001876。首轮交付相同，下一轮的选词才分开。
2. 64 道开发题各交换物理卡复验一次，按两张卡都与同卡 A1 完全相同计，{same}。匹配要求原始 token ID、长度与结束记录同时相同。
3. **A1 改变了原 AR 的选词**。两卡均保持 A0 的题数为 {old}/64，按请求计为 {ar['old_exact']}/128。A1 自然解码 {ar['tps']} tok/s，历史 A0 为 {ar['prior_tps']} tok/s。不同文本的自然运行只能描述执行结果。下文单列相同文本或相同前缀的开销。
4. """+('本面板满足在固定 A1 数值口径下比较四组方法的条件。如果要求逐 token 保留 A0，目前不通过。' if allok else '尚未满足在统一 AR 口径下选型的条件，需继续核查首差。')+"""本次不启动 P1。结果仅覆盖这次提示、设备和软件版本。

## 样本和设备

SPEED-Bench v1.1，revision `fa4e669bee2a4393c56aa8ed05a7c667897f9590`。只使用已曝光的高熵 open_books，8K 和 32K 各 32 题，封存的 808 题未使用。服务器 `main1/new-test.json` 是这 64 题的既有私有清单。首轮每卡每档每折 4 题，第二轮交换。四种方法同题同卡；8 题一块切换普通与投机引擎，投机方法轮换。验证深度为 k+1，B 的 k 固定为 3，C 为 linear11，D 为 lean11，C/D 的 k 由原控制器决定，上限 15。

Qwen3.5-9B 及自身 MTP，BF16 权重和 KV，FP32 递归检查点，ReplaySSM 32 槽，完整历史。SGLang 0.5.19、PyTorch 2.9.1+cu128、Triton 3.5.1，TP1、batch 1、独立 CUDA Graph。两张普通 RTX 4090 的匿名设备编号、运行参数、实际图宽和配置散列见 `receipts/manifest.json` 与 `capture.csv`。temperature 0、top_k 1、seed 1、EOS 248044/248046、最多 4,096 个新 token。自然生成以首个非空包后的实际交付量之和除以解码秒数之和，保留 EOS。重复率按每条输出内重复四元组比例计算，再逐条平均。触顶、尾轮裁剪与重复率独立统计。

## 首差证据

- 历史短测 rep2 的两种方法各 5/10 与同卡旧 AR 出现真实首差，其余是公共前缀相同而长度不同。rep3 共 8/8 条出现真实首差，详见 `historical_against_ar.csv`。旧控制器 S+1 只用于还原历史案例。
- 在 `32-02`，原 C9-11 首轮宽度 4，S+1 宽度 3，均首拒后交付 4913。相同已提交文本下，两份有效状态与目标 KV 已不同。下一轮都使用宽度 3，C9-11 第 3 枚在 303 与 364 上并列 21.875，全词表 argmax 为 303；另一条为 364。固定先前宽度 4 的历史，当轮宽度 3/4 分别选 303/364；先前宽度 3 的历史下，同样的当轮宽度均选 364。固定当前宽度 3 换历史时，第一个不同点在第 0 层 GDN 递归输出。见 `history_cross.csv`。
- `32-06` 的同快照 4/8 先在第 0 层 BA 门控投影出现差异，14 个分量不同，最大差 0.0625。8/9 在第 3 层全注意力核心首先出现差异。原两条轨迹第 8 枚都给出 852，原 AR 给出 3422。两者在投机路径上均为 15.875，另一路还存在第三个并列项。第 57 枚两边宽度同为 3，C9-11 在 11 与 421 上并列 23.0，argmax 选 11，S+1 为 421 得 23.0、11 得 22.875。两边最近一次合并前已分别生成 38 和 54 枚。合并时点不同不能单独证明这一处翻转全由合并造成。
- 探针在延伸草稿之前克隆真实词表分数，逐行验证接受前缀和目标补发，计并列项数。908 个诊断分支共 2,798 个提交行，其中 90 行出现并列且 top-2 返回的第一个 ID 与真实 argmax 不同。更早探针只含 233 个观察点，新探针增加门控归一化后为 257 个。按真实层号保留 `3.core` 与 `4.core`。重放同宽度和改变被拒后缀的负对照均未见错误接受或有效状态污染。宽度汇总原来用动态列表的末项标记拒绝后缀，追加其他分支后错标 48 个宽度。已按标签重取，复核只有 w2 改动，分数和提交不变。

## 修复与消融

目标侧投影和 LM head 固定分块归约，门控 RMS 统一单行归约；全注意力沿绝对逻辑位置分配 32 个分片，按原因果范围读取历史及候选，保留 FP32 部分量与归并。GDN 用相同顺序从原始有效记录重放和合并，在同一个候选验证 kernel 内更新多行。AR 用真实单行解码，保留独立的状态提交入口。投机控制器、草稿延伸、调度策略、模型参数和结束规则未替换。该实现改变了原版 AR 算术顺序和环记录语义。称为最小修复的依据是以下组件级回退测试，未证明这是唯一实现或全局最低成本。

"""+(dest/'diagnostics.md').read_text()+"""

旧版只关闭目标验证层 BF16 降精度归约时，AR 和 LM head 的开关仍开，重点对照仍有 12/18 组分数不同。仅固定矩阵乘的 mm01 仍有 6/18。fix01 还缺门控 RMS 对齐，8/9 的归约分块会变化。nohead 恢复原词表投影后，尽管投机宽度间没有复现分数差异，10/10 个单行 AR 对照都与多位置分数不同。nogdn01 只恢复原 GDN 时，主动提前合并有 2/2 出现分数差异。fix02 和 same1 在两张卡各自通过 93 组宽度、后缀和合并对照，以及 10 个单行和 13 个同前缀交叉对照。合并改变物理布局，按有效前缀、后续分数和选词判断逻辑一致性。数据见 `receipts/width_top2.csv`、`receipts/logit_counts.csv`、`widths.csv` 和 `first_chain.csv`。

## 自由生成复验

短例 10 题 × 4 方法，长例 4 题 × 4 方法，均与 A1 对齐。3 题重叠，均不计入正式 512 条。长例中的同卡结果如下。

"""
header+=table(['题号','A0 长度','A1 长度','首差序号','A1 重复 %','结束'],[(r['key'],r['old_n'],r['output_tokens'],r['old_cmp_first']or '—',r['dup4_pct'],json.loads(r['finish'])['type'])for r in rows('long_pairs')if r['method']=='ar'])
header+='\n\n例如 32-06 的四组输出一致，仍全部触顶。数值一致性不保证生成质量。\n\n'+(dest/'panel.md').read_text()
header+='\n\n### 同卡、跨卡及尾轮\n\n'+table(['方法','同卡对 A1','同方法跨卡相同题数','发生尾部裁剪的请求','裁掉 token 数','未交付轮数','平均首包秒'],[(z,s[z]['exact']+'/128',c[z]['across_cards']+'/64',a[z]['n_clipped'],a[z]['clip_tokens'],a[z]['nonemitting'],a[z]['ttft_mean'])for z in modes])
header+='\n\n### 修复前后可比部分\n\n'
if (dest/'same_text_cost.csv').exists():
 header+='同一方法在同卡、同题且整条输出及结束标志与旧版相同的部分。没有列出的方法没有这样的配对。\n\n'+table(['档','方法','配对数','不同题数','旧 tok/s','新 tok/s','变化 %'],[list(r.values()) for r in rows('same_text_cost')])+'\n\n'
else:header+='没有同方法同卡整条输出相同的配对。\n\n'
if (dest/'matched_windows.csv').exists():
 header+='以下仅取两边实际流式包末位置相同且到该位置为止 token 完全相同的窗口。各行可能使用不同样本，不将窗口数当成独立题数。\n\n'+table(['方法','门槛','有效配对','不同题数','旧 tok/s','新 tok/s','变化 %'],[(r['method'],r['threshold'],r['pairs'],r['unique_prompts'],r['original_tps'],r['p0_tps'],r['delta_pct'])for r in group(rows('matched_windows'),'group')])
header+='\n\n这些历史对照没有同一时段随机交错，不能剥离系统波动和轨迹选择效应。即使只有首个分支不同，整题就可能走向完全不同的重复段。\n\n'
header+='### 修复后相对固定 3 枚的速度\n\n'+table(['档','比较','相对变化 %','题级重采样 95% 区间 %','较快题数'],[(r['group'],r['comparison'],r['gain_pct'],r['lower']+' 至 '+r['upper'],r['faster_prompts']+'/'+r['unique']) for r in rows('prompt_bootstrap') if r['comparison'] in ('C/B','D/B')])
header+='\n\n同题两卡一起重采样 5,000 次，种子 20261218。区间反映开发题之间的差异，未估计独立任务上的收益。没有根据吞吐选择本次数值改动。\n\n'
header+=('B、C、D 自由生成没有相对 A1 的分叉，因此未触发额外的固定参考轨迹恢复试验。A1 对 A0 的变化单列。' if allok else '仍有分叉，须在首差处核查同一轨迹状态恢复，不能宣称自由生成等价。')
header+="""

## 归档与局限

- `panel_pairs.csv` 为逐请求证据，`swapped.csv` 为跨卡对齐，`disagreements.csv` 含旧版对照和短测的长度差异。`receipts/panel*_kln.jsonl` 逐轮记录 k、L 和 N。首差按输出第 1 枚起计，绝对输入位置从 0 起计。short/long 与正式面板分别统计。
- `receipts/original.json`、`weights.sha256`、`runtime.sha256`、`manifest.json` 和 `panel0.patch` 在收据目录。最初 orig01 与 red01 的 AR 探针在 GPU 完成前读计数失败，保留退出记录；只在探针内加读前同步，分别以 ar00、ar01 补采。正式自由生成无该重型探针。失败与任务退出见 `receipts/failures.json`、`receipts/execution.json`。
- 未取得原严格探针补丁与配套脚本，按完整实验协议实现并核查了等价探针。参考提交与工作树差异见 `reference.json`。实际重跑见同名部署目录 README。原始私有记录留在授权实验目录。
"""
(dest/'REPORT.md').write_text(header)
print('audit',same,'A1 vs A0',old,'cross',allok)
