"""Convert verified release tables and supplemental, non-scoring audits to a Chinese report."""
from pathlib import Path
import csv,json,sys,statistics
from collections import Counter
root=Path(sys.argv[1])
def obj(f):return json.loads((root/f).read_bytes())
def rows(f):return list(csv.DictReader((root/(f+'.csv')).open()))
def n(x):return f'{float(x):.3f}'
def table(h,lines):
 return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(str(t) for t in row)+' |\n' for row in lines)
def ci(v,a='lo95',b='hi95'):
 return '['+n(v[a])+', '+n(v[b])+']'
refs=rows('T1_quality');pair=rows('T3_paired');c=rows('T4_cost')
ar=obj('ar-proof.json');kv=obj('kv-proof.json')
assert all(sum(x['neq'])==0 for x in ar) and sum(x['hashes_ok'] for x in ar)==8
assert all(v['official_incremental']['top1']==15 and not v['production_vs_official']['logits']['neq'] for v in kv)
assert all(x['shared_prefix']=='1' for x in rows('checks'))
cfg=obj('manifest.json')
assert len(refs)==8 and len(pair)==6
text=['''# Ling-3.0-tiny 草稿质量实验
## 结论与取舍

**优先保留现有 base MTP 作为部署对照，另行验证 UBTree 检查点的 DFlash 单链骨干能否带来真实吞吐收益。** 在相同 A1 贪心前缀上，D 的 15 枚草稿平均连续命中 10.567 枚和 9.412 枚，按题重采样的 95% 区间下限均超过 5。只换第 24 层的两个版本 B、C 都没有改善。

首枚不是差异的主要来源。8K 和 32K 下 D 相对 A 各多命中一个起点的首枚，连续到第二枚则分别多 31 和 25 个起点。第三枚之后差距继续扩大。按每题等权，A 与 D 的 8K 均值是 2.152 和 10.551，32K 是 1.931 和 9.339。D 在 8K 的 16 题上均胜，在 32K 是 13 胜、1 平、1 负。

结果高度依赖可复用的文本。32K 中，后续 15 枚在题面或先前输出中均未整段出现的 43 个起点上，D 的均值只有 2.581。全部起点的均值不能当作新内容上稳定接受 4 至 5 枚的证据。主表不排除重复、触顶或短答案。

## 表 1　首拒前连续命中数

每个起点权重相同。L15 统计首个错误之前的草稿数，不含锚点和目标补发。Lk 将 L15 截到 k。D 永远一次运行 16 个位置。表中较短深度只描述候选前缀，不代表执行过更小的块。''',
table(['输入','头','题 / 起点','L2','L3','L4','L5','L8','L15','L15 中位数','均值 95% 区间','15 枚全中'],(
 [x['length'],x['q'],x['questions']+' / '+x['anchors'],*[n(x['L'+str(k)]) for k in (2,3,4,5,8,15)],n(x['median_L15']),ci(x),x['right_censored']+' ('+n(100*float(x['right_rate']))+'%)'] for x in refs)),
'''A 是 tiny-base，B 是 tiny-base-midtrain，C 是 tiny-base-30T。D 是 UBTree 检查点的 DFlash 单链骨干消融，改变了网络、特征与生成方式。选择器、树构建和树验证均关闭。15 枚全中时 L15 记作 15，无法推断更长草稿的接受数。

只有 D 的两档点估计及 95% 区间下限均超过 4 和 5。若只对 D 的已生成候选做截断统计，8K 平均 L5 为 4.386、L6 为 5.157，32K 平均 L5 为 3.891、L6 为 4.563、L7 为 5.227。原 C5-11 依赖逐枚停止，一次出完整块后再裁剪不能省掉生成该块的计算。

## 表 2　有多少起点连续命中到第 j 枚

完整的 15 个位置见 [T2_survival.csv](T2_survival.csv)。条件接受率的分母是到达上一枚的起点数，分母为零时为 NA。''']
sur={(r['length'],r['q'],int(r['position'])):r for r in rows('T2_survival')}
def fr(x,j):
 r=sur[x['length'],x['q'],j]
 return r['survive_num']+'/'+r['survive_den']+' ('+n(100*float(r['survival']))+'%)'
text.extend([table(['档位','头','首枚','≥2','≥3','≥4','≥5','≥8'],([x['length'],x['q'],*[fr(x,j) for j in [1,2,3,4,5,8]]] for x in refs)),
'![两档连续接受曲线](survival.svg)',
'''## 表 3　相对 A 的平均连续命中数差值

在各输入档内部按原始低熵和高熵分层。每次按题有放回抽样，保留所抽题的全部起点和四种方法，重算总命中数之差除以抽中起点数。使用 NumPy PCG64，种子 446，先 8K 再 32K，每档 10,000 次。六项比较以 Bonferroni 单项 99.167% 区间控制整体错误率。胜平负按每题平均值比较。''',
table(['档位','比较','差值','逐比较 95%','Bonferroni 同时区间','题级胜 / 平 / 负'],([v['length'],v['q']+' − A',n(v['delta']),ci(v),ci(v,'lo_simultaneous','hi_simultaneous'),' / '.join(v[s] for s in ('wins','ties','losses'))] for v in pair)),
'''B 在 8K 的区间跨零，差异未确认。B 在 32K 及 C 在两档的区间均低于零。没有证据支持为 B、C 追加吞吐测试。D 在两档都高于 A，值得单独做长上下文在线实现与同题测速。

## 表 4　分阶段成本

以下耗时为 CUDA Event 区间的起点均值，显存为 PyTorch 进程级分配峰值。不同进程加载的模型范围、缓存方式与计时起点不同，不能将其相除推断速度或显存优势。''',
table(['输入','头','进程峰值 GiB','原生已有首枚后再提 14 枚 ms','D 全前缀重建与块前向 ms','D 共享 LM head 与 argmax ms'],(
 [x['length'],x['q'],n(x['stage_peak_GiB']),*[n(x[k]) if x[k]!='NA' else '—' for k in ('native_remaining14_incl_head_ms','D_rebuild_ms','D_lm_head_top1_ms')]] for x in c)),
'''A–C 同时驻留目标与草稿。首枚来自预填充或上轮提交后延伸。其余提案计入草稿前向、LM head、组装验证输入等操作，计时在实际目标验证和写盘之前截止。首次正式提案前单独预热。A 额外驻留少量特征缓冲。D 卸载目标主体，只保留目标 embedding、LM head 和草稿骨干。D 的首个事件在前缀隐藏特征已搬到 GPU 后记录，经过独立样本预热。每个起点都重新计算真实历史，正式数据没有增量重建时间。

D 特征来自 A 的真实前向。8K 和 32K 采集所含预填充前向分别平均 710.216 和 4426.031 ms/题，特征复制、校验和写入另为 973.262 和 3185.787 ms/题。前者包含目标前向，不能独立解释为抽取特征的额外开销。阶段峰值在两档共用同一进程，未按长度重置。未测全链在线吞吐。

## 额外检查　重复与自然结束

以下为事后敏感性检查，分组有重叠。以紧随起点的完整 15 枚参考 token 为单位，在题面和起点之前的输出中分别查找完全相同的连续片段。这个检查不判断语义新颖度，也无法排除更短片段的重复。评分后才做分组。'''])
names={'natural_eos':'自然 EOS','length_cap':'4096 触顶','already_in_output':'此前输出已出现','new_to_output':'此前输出未出现','in_prompt':'题面已出现','new_to_prompt_and_output':'两处均未出现','natural_eos_and_new':'自然 EOS 且两处均未出现'}
text.extend([table(['档位','子集','题 / 起点','A','B','C','D'],([v['length'],names[v['subset']],v['prompts']+' / '+v['n'],*[n(v[x]) for x in 'ABCD']] for v in rows('diagnostic_slices') if v['subset'] in names)),
'''在 32K 中，整段已在此前输出中出现时 D 达到 14.118。自然 EOS 且整段未在题面或先前输出出现时，D 为 2.313，A 为 1.344。这个子集只有 7 题、32 个起点。建议后续预先固定这类分组，保留总体对照，拆分复制型与生成型负载，分别考察质量和净吞吐。没有据此改变本轮样本。

## 完整性和因果核验

- 只读 P2.7 的 32 道曝光开发题。历史私有输出在本机原路径不可用，按原参数重建了 32 份 A1 并逐题匹配历史输入、输出哈希、长度和停止原因。A 的 B03 重建覆盖相同 32 题，全部匹配 A1。v3-speed32-096 仅输出 17 枚，首个起点已只剩 16 枚，不满足剩余大于 16 的约束。主面板仅取 oct=1 且 strict=1。8K 16 题、127 个起点，32K 15 题、119 个起点。共 984 条唯一候选链，零缺失，无封存题。
- A、B、C 的第 24 层各 403 个输入张量，加载时逐一校验字节、形状和 dtype。B、C 各自与 A 同名张量完全相同数均为 0。共享目标 embedding 与 LM head 的设备指针。专家张量经原加载器合并，实际映射到 18 个唯一参数名。全部 A 候选的 SHA-256 与 L15 均逐起点复现历史记录。
- 每个草稿头独立预填充和维护 KV。A 按原固定三枚轨迹运行，B、C 在接近指定轮界时缩短过渡轮。只差一个位置且 k=1 会全接受时，先还原快照，再令这一个过渡候选必被拒绝，检查补发 token 等于原提案已验证的目标首选。此操作仅用于到达指定前缀，未使用 A1 未来信息。B、C 分别有 36、45 次此类前缀对齐。15 枚正式候选均从自己的首枚种子自由递归生成，封存后才验证。每个起点核对已交付前缀、位置、页表、环与状态恢复。每题第一处做完整 KV 哈希核对。31 题 × 3 头 × 4 个实际深度 1、3、5、15，共 372 条抽查，真实验证接受数全部与 A1 首拒口径一致，候选共同前缀也一致。其余正式 A–C 的 15 枚链也逐条核实实际验证结果。
- D 使用官方 PyTorch 骨干和独立逐层适配实现。按零起始第 4、8、12、16、22 层输出加残差后拼接特征，前缀截至锚点之前。一枚锚点加 15 个 mask，块内非因果全注意力，使用原始位置、RoPE 和目标词表，最后 15 行各取全词表 argmax。严格载入 58 个张量，只排除 7 个选择器参数。每个起点先保存候选，再由独立评分端读取未来文本。
- 真实短样本两档各 2 个起点，完整重建的五层输出、15 行 logits 及 top-1 与官方参考逐项一致。更改独立模拟评分端未来输入时，候选哈希不变。增量缓存与完整重建的第二个起点出现 logits 差异。额外 4 题交叉检查发现相同特征按不同长度分段时，首个可见偏差已在输入线性投影 fc，旧段 K/V 完全一致，新增段 K/V 有差异。4 次增量对照仍各有 15/15 个 top-1 一致，不能保证全量一致。正式 D 全部采用完整重建，每次丢弃临时块与缓存。另按短题和高重复题各取两档样本，逐 token 普通 AR 独立重跑至第二个起点，共核验 8 个前缀。91,912 行历史、705,884,160 个五层特征值逐项相同，未观察到投机后缀污染。仅限已查位置。
- A1 与 A–C 复用项目版 SGLang 0.5.19。B03 和三个实际 MTP 头沿用 32 槽 ReplaySSM、FP32 递归状态、完整 BF16 KV、目标和延伸各 16 路 Split-KV。D 为离线 SDPA 单链核验，未部署官方树服务。所有 GPU 实验使用上海同一张普通 RTX 4090，TP1、batch 1，非思考模板、greedy、seed 1，自然 EOS，最多 4096 枚。
- 统计只以题为独立样本。所有 15 个深度核对了截断均值与生存率之和的恒等式。服务端从原始记录复算后，独立脚本用逐题整数计数和抽样重数再次核对。结果已脱敏，原始文本、权重、token、隐藏特征及日志只保留在授权机。

## 复核入口

[模型、代码和环境](manifest.json) · [完整质量表](T1_quality.csv) · [逐位置](T2_survival.csv) · [配对](T3_paired.csv) · [成本](T4_cost.csv) · [逐起点](chains.csv) · [题等权](prompt_equal.csv) · [重复分组](diagnostic_slices.csv) · [AR 特征](ar-proof.json) · [分块数值](kv-proof.json) · [覆盖](coverage.csv) · [错误与限制](exceptions.md) · [复跑说明](../../deployment_variants/20261220/kda_draft_quality_20261220_1429/README.md)

以 [官方部署清单](https://github.com/inclusionAI/ubtree/blob/ac8e77187d63d4996e2994f2eaec4ba6acedf00a/models.json) 和 [固定的 UBTree 检查点](https://huggingface.co/inclusionAI/Ling-3.0-tiny-UBTree/tree/b66e47ee6a91f13ee5c884d07fb50580a22a1efb) 为依据。原后训练目标的 42 文件清单见固定输入目录，41 份与 [Ling 目标版本](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) 匹配，差异仅在 README。'''])
assert sum(r['rows'] for r in ar)==91912
(root/'REPORT.md').write_text('\n\n'.join(text)+'\n')
