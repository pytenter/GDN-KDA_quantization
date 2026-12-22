"""Write interpretations using only complete, independently checked measurement records."""
from windows import *
import json
P4=root/'tables/4B';d=root/'data/4B'
def obj(p):return json.loads(p.read_bytes())
def pct(x):return f'{float(x):+.3f}%'
def change(x):return pct((float(x)-1)*100)
def evidence(x):
 if float(x['lo95'])>0:return '在这套开发题上有正向证据'
 if float(x['hi95'])<0:return '在这套开发题上出现退化'
 return '区间包含零，尚不能确认有提升'
assert obj(P4/'independent.json')['passed']
C={(x['scope'],x['reference'],int(x['cap'])):x for x in read(P4/'comparisons.csv')if x['metric']=='decode'}
def result(s='all',b='SVIP',cap=4096):return C[s,b,cap]
s=result();b=result('all','CV4');z=[]
z.append('**主比较**中，M1 对 SVIP 的综合解码变化为 '+pct(s['gain_pct'])+'，'+evidence(s)+'。题级为 '+s['wins']+' 胜、'+s['ties']+' 平、'+s['losses']+' 负。M1 相对四档折外固定变化为 '+pct(b['gain_pct'])+'，'+evidence(b)+'。')
z.append('输出上限从 512、1,024、2,048 增至 4,096 时，M1 对 SVIP 的综合解码变化依次为 '+'、'.join(pct(result('all','SVIP',c)['gain_pct'])for c in [512,1024,2048,4096])+'。不同窗口改变了长短回答的贡献，窗口间变化不能单独归因于生成位置。')
rates={(x['scope'],x['method']):x for x in read(P4/'rates.csv')if x['cap']=='4096'}
def n(v):return f"{float(v):.3f}"
for g in ['8K','32K']:
 x=result(g);t=rates[g,'M1'];u=rates[g,'SVIP']
 lead='每轮多交付的收益超过了额外轮时' if float(x['delivery_ratio'])>float(x['round_ms_ratio'])>1 else ('每轮额外耗时抵消了交付量的增加'if 1<float(x['delivery_ratio'])<float(x['round_ms_ratio'])else '吞吐取决于两者的比值')
 z.append(f"**{g}** 的 M1 平均提议 {n(t['mean_k'])} 枚，SVIP 为 {n(u['mean_k'])} 枚。按两卡等权分解，M1 每轮交付变化 {change(x['delivery_ratio'])}，每轮时间变化 {change(x['round_ms_ratio'])}，{lead}。")
G={'low_8K':'低熵 8K','low_32K':'低熵 32K','high_8K':'高熵 8K','high_32K':'高熵 32K'}
lo,_,_,hi=sorted(G,key=lambda x:float(result(x)['gain_pct']))
z.append(f"按熵和长度分组，对 SVIP 的点估计最高为 {G[hi]}（{pct(result(hi)['gain_pct'])}），最低为 {G[lo]}（{pct(result(lo)['gain_pct'])}）。各组只有 8 题。")
inf=list(read(P4/'influence.csv'));x=[float(a['diagnostic_leave_one_out_pct'])for a in inf]
z.append(f"为检查单题影响，另做描述性逐题留一诊断，M1 对 SVIP 的综合点估计范围为 {min(x):+.3f}% 至 {max(x):+.3f}%。主表保留全部题目和长耗时轮。")
fix=list(read(P4/'selection.csv'))
chosen=[r for r in fix if r['cap']=='4096'and r['chosen']=='1']
edge=sum(int(r['k'])==max(int(a['k'])for a in fix if a['entropy']==r['entropy']and a['context']==r['context'])for r in chosen)
rec='值得优先补齐固定深度，用于检验上边界之外的更长草稿。' if edge>=1 else '暂不优先扩大深度扫描。若要声称超越完整的固定深度范围，仍需补齐 1～15。'
z.append('**是否补齐全深度**　4,096 窗口的 16 个折外选择中，有 '+str(edge)+' 个选中预设四档的上边界。'+rec+'本轮没有测量四档之外的 4B 结果，未启动追加实验。')
(root/'scripts/findings.md').write_text('\n\n'.join(z)+'\n')
tail=list(read(P4/'round_tails.csv'))
a=obj(d/'complete.json')
note=['# 异常与重试记录','## 正式请求',f"两卡完成 {a['ar']} 条 A1 与 {a['spec']} 条投机请求。私有侧发现的分叉收据数为 {a['divergences']}，子进程非零退出数为 {a['errors']}。逐次引擎启动、阶段标记和退出码见 [attempts.csv](data/4B/attempts.csv)。预热和短测不计入 224 条。",'## 独立预检','初版准备脚本只接受一个 EOS ID，实际 tokenizer 与配置中存在两种结束标识。预检改为识别 248044 和 248046，重新核对原文摘要、模板和全部输入 ID。未修改推理参数或引擎停止逻辑。','历史未修正的 attention 在前缀长度 274、宽度 16 时复现了 14 行非有限值。本次沿用上轮已修实现，28 组边界形状均未出现非有限值，原有的有限行保持一致。','运行时对未使用的多模态处理器出现可选依赖 numba 导入提示。本轮使用 language-only，实际文本模型和投机路径的校验见环境与资格收据。','## 长轮与计时边界','逐轮交付间隔达到 100 ms 的记录单列。该阈值只用于展示，不参与计时筛选或排名。主机前向时钟包含必要的等待，和 GPU 内核时间口径不同。仅凭峰值不能认定某个内核或控制器是原因。']
for meth in ('M1','SVIP','固定组'):
 sub=[x for x in tail if ('M1' if x['method']=='linear11'else 'SVIP' if x['method']=='svip-tuned'else '固定组')==meth]
 y=max(sub,key=lambda v:float(v['max_ms']))
 note.append(f"{meth} 有 {sum(int(v['ge100ms']) for v in sub)} 轮达到 100 ms。最慢一轮 {n(y['max_ms'])} ms，同轮主机前向 {n(y['max_forward_ms'])} ms，出现在 {y['key']} 的 {y['method']} 第 {y['max_at']} 轮。")
note.extend(['## 报告归档恢复','首次归档在全部请求和独立统计核验完成后中断，原因是 findings.py 缺少 json 导入。已补上导入并从同一批收据重新生成报告和校验和。原始计时不变，没有重跑 GPU。'])
note.append('逐请求分位数见 [round_tails.csv](tables/4B/round_tails.csv)。每题对主比较的影响见 [influence.csv](tables/4B/influence.csv)。')
(root/'ANOMALIES.md').write_text('\n\n'.join(note)+'\n')
