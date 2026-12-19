"""Assemble the P1 Chinese report only from independently verified files."""
from pathlib import Path
from tables import table,pair,fmt
import csv,json,sys,math,collections
from analyse import labels,cellnames,ours,CV,fix
def run(out):
 d=out/'tables';root=out/'public'
 read=lambda f:json.loads(f.read_text())
 fetch=lambda s:list(csv.DictReader((d/(s+'.csv')).open(encoding='utf-8-sig')))
 t3=fetch('T3_methods');t4=fetch('T4_low96');t2=fetch('T2_fixed');t5=fetch('T5_paired');t6=fetch('T6_subgroups');t7=fetch('T7_stages')
 integrity=read(root/'formal/independent.json');assert integrity['checked']==7168 and integrity['a1']==6656 and integrity['cross']==3584
 a0=read(root/'formal/a0.json');a1=read(root/'formal/a1.json');cross=read(root/'formal/cross.json')
 decision=read(d/'decision.json');gate=read(root/'gate.json');bound=read(root/'boundary.json')
 res=[];add=res.append
 def series(t,c,m):return next(x for x in t if x['cell']==c and x['method']==labels[m])
 def find(c,m,tag='all'):
  return next((x for x in (t5 if tag=='all'else t6) if x['candidate']==labels[ours]and x['control']==labels[m]and x['cell']==c and x['subset']==tag),None)
 def compare(m,tag='all'):
  return '，'.join(x+' '+(pair(v) if (v:=find(x,m,tag)) else '无样本') for x in cellnames)
 def classify(m):
  wins=[c for c in cellnames if float(find(c,m)['lower_pct'])>0]
  losses=[c for c in cellnames if float(find(c,m)['upper_pct'])<0]
  return f'4 个条件中有 {len(wins)} 个区间完全为正，{len(losses)} 个完全为负，{4-len(wins)-len(losses)} 个覆盖零。'
 clear=all(x['status']=='equal'for x in cross+a1)
 assert clear==(not integrity['differences'])
 assert decision['freeze']==(clear and all(float(x['lower_pct'])>-1 for x in decision['tests']))
 add('# GDN Adaptive MTP P1 跨熵评估与组件取舍')
 add('## 结论')
 if not clear:add('发现输出分叉，正确性门槛未通过。以下吞吐仅用于诊断，暂停冻结和留出测试。')
 elif decision['freeze']:add('**支持优先冻结 C5-11。** 八项预注册比较的配对 95% 区间下界均高于 −1%，输出核验通过。可以准备独立留出测试，本轮没有读取或启动留出面板。')
 else:
  bad=[x['cell']+' vs '+x['control'] for x in decision['tests'] if x['criterion']=='inferior']
  weak=[x['cell']+' vs '+x['control'] for x in decision['tests'] if x['criterion']=='insufficient']
  add('**暂不冻结 C5-11，也不建议直接进入独立留出测试。** '+('已确认超过 1% 退化的条件为 '+ '、'.join(bad)+'。' if bad else '')+('区间未能排除 1% 以上退化的条件为 '+'、'.join(weak)+'。' if weak else '')+'继续保留对应对照，不按测试成绩事后切换策略。')
 add('## 实测吞吐与同题比较')
 add(table(['条件','A1 AR','Fixed-3','折外固定','V3','C9-11','C5-11','C5-11 对 Fixed-3','C5-11 对 V3'],[[c]+[fmt(series(t3,c,m)['tps'])for m in ['ar','fixed3',CV,'v3','lean11',ours]]+[pair(find(c,'fixed3')),pair(find(c,'v3'))]for c in cellnames]))
 add('吞吐单位为 tok/s。方括号是相对提升的配对 95% 区间，单位为百分比。按同一卡、同一提示的两种方法配对，同题两卡一起重采样。所有正式样本均保留。')
 add('## 正确性与执行范围')
 add(f"主面板 6,400 条，补充 768 条，合计 {integrity['checked']:,} 条，256 道已曝光开发题。投机对同卡 A1 完整一致 {sum(x['status']=='equal' for x in a1)}/{len(a1)}，跨卡一致 {sum(x['status']=='equal' for x in cross)}/{len(cross)}。A1 对原版 A0 有 {len(set((x['device'],x['key'])for x in a0 if x['status']!='equal'))}/512 个题卡组合不同。按原始 token、长度和停止原因比较，不以文本相似度替代。见 tables/a0.csv、a1.csv、cross.csv。")
 add('Qwen3.5-9B 原生 NEXTN，两张普通 RTX 4090，各自 TP1、batch 1。贪心、关闭思考、seed 1，4096 个新 token 上限，自然 EOS。BF16 权重及 KV，FP32 ReplaySSM 32 槽，完整历史，目标验证和草稿延伸均走分组 32 路 Split-KV 和 CUDA Graph。引擎自带的 adaptive_controller 关闭，项目控制器在草稿分段图上工作。Fixed-1 至 Fixed-15 调用原生固定路径。')
 add(f"资格短测共 {sum(x['rows']for x in gate['results'].values())} 条，覆盖 2–16 个实际验证位置，首拒、部分接受、全接受、环合并和回滚。冻结 V3 的 896 个历史动作与 GPU 一致。独立短前缀试验有 {bound['bad']}/195 个原始组合出现非有限值，原因为全遮挡分片负无穷相减，隔离保护后全部通过。最短正式输入 7,740 token，保持 P0 aligned2。长输入未出现该边界问题。")
 add('首次启动资格检查时缺少旧部署设备清单，在加载模型前退出。修复后从当前任务写入实际设备信息，失败日志独立保留。正式验收依据为服务器独立扫描及脱敏收据的本地可复算校验，资格检查和分项诊断不进入主表。')
 add('## 十三个研究问题')
 add('### Q1 至 Q3　历史低熵性能与新旧算法')
 for c,h in zip(['Low 8K (96)','Low 32K (96)'],[142.787,140.366]):
  v=float(series(t4,c,'v3')['tps']);a=float(series(t4,c,ours)['tps'])
  add(f"{c} 原始 V3 为 {v:.3f} tok/s，C5-11 为 {a:.3f} tok/s。V3 相对历史 {h:.3f} 的描述性变化为 {(v/h-1)*100:+.3f}%，本轮 C5-11 对 V3 为 {pair(find(c,'v3'))}。历史比较不能单独归因于数值修复。")
 add('主面板的 C5-11 速度见上表。对 V3 的区间结论为 '+classify('v3')+'工程非劣效判定见 tables/decision.json。')
 add('### Q4 至 Q7　固定深度与已有规则')
 for m in ['fixed3',CV,'svip-tuned','fast','specpp','dv','svip-plus']:
  add(f"**对 {labels[m]}**　{compare(m)}。{classify(m)}")
 add('SVIP、SpecDec++、Draft & Verify 都是原生 MTP 上的论文决策规则适配。S-fast 是调优版，SVIP+1 是内部强对照。上述比较与相对普通 AR 的总收益分开。')
 add('### Q8 与 Q9　一步补齐及成本模型')
 for m in ['linear','lean11']:add(f"**对 {labels[m]}**　{compare(m)}。{classify(m)}")
 add('C5-00 对 C5-11 检查两个补齐开关同时启用的效果，不能分离首步和后续动作。C9-11 对 C5-11 检查冻结的成本配置。')
 add('### Q10　自然 EOS 与低重复')
 for s in ['eos','cap','lowrep']:add(f"**{s} 对 Fixed-3**　{compare('fixed3',s)}。")
 add('按同卡 A1 划分子集。T6 列出每组净节省秒数、样本量与贡献比例。触顶不代表无效，低重复与自然 EOS 存在交集。')
 add('### Q11　32K 相较 8K 的变化')
 for x in fetch('length_change'):
  if x['method']=='C5-11':add(f"{x['entropy']} 组变化 {float(x['tps_change']):+.3f} tok/s，其中轮时贡献 {float(x['round_effect_tps']):+.3f}，提交量贡献 {float(x['commit_effect_tps']):+.3f}。两档题目不同，不能据此证明长度因果。")
 add('### Q12　分项瓶颈')
 for c in cellnames:
  x=series(t7,c,ours)
  costs={v:float(x[k])for k,v in [('verify_ms','目标验证及提交'),('draft_proposal_ms','草稿提案'),('extend_ms','草稿延伸'),('ctrl_gpu_ms','控制器特征与决策')]}
  add(c+' 的 C5-11 诊断中最长的已测分项为 '+max(costs,key=costs.get)+f'，占用 {max(costs.values()):.3f} ms/轮。')
 add('分项每格两条独立提示，分别在 8K 和 32K 所在卡上计时。CUDA 事件包含流上等待，控制器读回和嵌套事件不能简单叠加，不用诊断速度替代正式结果。')
 add('### Q13　是否恢复 V3 的判断间隔')
 for c in cellnames:
  v=series(t3,c,'v3');a=series(t3,c,ours)
  add(f"{c} 每轮决策次数 V3 为 {fmt(v['decisions'])}，C5-11 为 {fmt(a['decisions'])}。每千 token 额外控制器回读分别为 {fmt(v['control_reads_per_1k'])} 与 {fmt(a['control_reads_per_1k'])}。")
 add('V3 与 C5-11 同时改变特征、动作选择和成本模型。单凭这两种方法的总吞吐不能确定判断间隔的独立贡献。'+('按预注册标准可将 V3 和 C9-11 从主部署候选中移除，保留复现代码与记录。'if decision['freeze']else '保留 V3、C5-11 和 C9-11 的冻结实现，证据不足以直接删除更复杂的组件。'))
 add('## 统计与复现')
 add('解码吞吐取首个非空包后总交付量除以对应总秒数。重复次数不增加独立题数。每个主条件按其余 24 题选最佳固定 k，8 题折外测量，完整并列取较小 k。重采样 10,000 次，每次重选，种子 20261218。按题重采样的 95% 区间为逐比较区间，未作多重校正。非劣效界限事先固定为 −1%。这是开发集证据。')
 add('[七张实验表及图](tables/TABLES.md) · [逐请求](tables/cases.csv) · [逐题配对](tables/per_question.csv) · [逐轮记录](public/formal/kln.jsonl.gz) · [复算说明](tools/README.md)')
 (out/'REPORT.md').write_text('\n\n'.join(res)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
