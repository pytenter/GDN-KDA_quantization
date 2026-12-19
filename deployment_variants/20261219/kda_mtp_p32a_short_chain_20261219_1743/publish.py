"""Construct the nine Markdown/CSV tables from recalculated statistics."""
from shared import *
from pathlib import Path
import sys
titles=['接受长度分布与同前缀上限','相同执行路径的成本和打平概率','预测第二枚连续接受','预测第三枚连续接受','第一枚后停止','是否追加第三枚','同前缀吞吐','控制器开销与打平预算','距事后上限的差距']
names=['T1_labels_oracle','T2_cost','T3_q2','T4_q3','T5_stops','T6_add','T7_pairs','T8_overhead','T9_gaps']
def index(rs,**kw):return next(r for r in rs if all(r[k]==v for k,v in kw.items()))
def fmt(x):
 if x is None or x=='':return '—'
 try:
  value=float(x)
 except (ValueError,TypeError):return str(x)
 return f'{value:.3f}'
def md(rs,fields,header):
 keys=fields.split();assert len(keys)==len(header.split()),(keys,header)
 lines=['| '+' | '.join(header.split())+' |','|'+'---|'*len(keys)]
 for r in rs:
  lines.append('| '+' | '.join(str(r[k]) if k in ('task','oracle','policy','arm','band','n','n_train','starts','test','positive','feature','group','change','added','win','hit','miss','wrong','missed_L1','L0','L1','L2','L3','k1','k2','k3','lost','correct','false_stop','success','prompts','metric','sample') else fmt(r[k]) for k in keys)+' |')
 return '\n'.join(lines)
def build(d):
 t=lambda f:rows(d/(f+'.csv'))
 out=[]
 for r in t('labels'):
  b=r['band']
  if r['sample']!='nonterminal':continue
  r=dict(r)
  for s in t('oracle'):
   if s['band']!=b:continue
   r['starts']=s['starts'];k=s['oracle']
   for field in ['lift','lo','hi','tok_s','k1','k2','k3']:r[field+'_'+k]=s[field]
  out.append(r)
 write(d/(names[0]+'.csv'),out)
 ov=t('T8_overhead')
 for task in ('q2','q3'):
  rs=[]
  for r in t('grade'):
   if r['task']!=task:continue
   arm=('D' if task=='q2' else 'E')+r['model'].split('_')[0]
   v=index(ov,band=r['band'],policy=arm)
   r['decision_us']=v['fee_us'] if 'early' not in r['group'] else ''
   rs.append(r)
  write(d/(names[2 if task=='q2' else 3]+'.csv'),rs)
 a=[None]+[t(n) for n in names]
 lines=['# KDA P3.2a 实验表','8K、32K 各 16 题。每个输入档包含 8 道高熵和 8 道低熵题。置信区间为按长度和熵分层、以题为单位配对重采样 10,000 次的 95% 百分位区间。每次整题保留所有起点和重复。区间以已拟合模型为条件，未做选模或多重检验校正。','P1、P2、P3 分别为同一分段图上预定 1、2、3 枚。Native2 为原生两枚。OLD 为 P3.1 的 Ours-01-K4。D 在第一枚后选 1 或 2，E 在第二枚后选 2 或 3，CF2 是满足预设条件才运行的组合策略。O12、O23、O123 使用事后信息。','F0 仅用当前位置最大概率，F1 使用累计置信度，F2 再加入此前最多八轮的接受情况。H、M、G 分别给 F2 单独加熵、概率间隔、logit 间隔。F3 三者全加。下划线数字表示看到了几枚草稿，early 表示仅凭第一枚信息预测第三枚。']
 def tab(i,text,fields,hdr,rr=None):
  lines.extend([f'## 表 {i}　{titles[i-1]}',text,md(rr or a[i],fields,hdr),f'[CSV]({names[i-1]}.csv)'])
 tab(1,'L 是连续接受的草稿数。分布使用所有非终止轮。事后上限只取严格回放起点，以分段 P2 为参照。每个候选的成本取三次均值，逐起点的选择使总交付量除以总时间最大。','band n L0 L1 L2 L3 starts lift_12 lift_23 lift_123','输入 轮数 L0 L1 L2 L3 严格起点 O12% O23% O123%')
 lines.append(md(t('oracle'),'band oracle starts tok_s lift lo hi k1 k2 k3','输入 深度集 起点 tok/s 提升% 下界% 上界% 选1 选2 选3'))
 tab(2,'整轮为独立墙钟计时。GPU 分项来自另外执行的分支，切图是 CPU 时间。分项可重叠，不相加。P2 相对 P1、P3 相对 P2 的打平概率为平均增量秒数乘分段 P2 吞吐，展示全档估计。实际决策价格只从相应训练折计算。','band arm starts tok_s ms proposal_ms target_ms accept_ms commit_ms extend_ms switch_us delta_ms price old_price','输入 路径 起点 tok/s 墙钟ms 提案ms 验证ms 验收ms 提交ms 延伸ms 切图µs 增量ms 打平概率 旧成本阈值')
 for i in (3,4):
  tab(i,'严格按题四折，分任务计算，各组共用样本。首枚 F1 复用 F0。ECE 按十个等宽概率箱计算。开销为整项决策对预定相同动作的配对增量，包括特征、预测、同步、CPU 读回和执行差异。负值保留。','band group test positive AUC lo hi AP BCE Brier ECE dAUC decision_us','输入 特征 轮数 正例 AUC 下界 上界 AP BCE Brier ECE 对F0增量 决策µs')
 tab(5,'严格同前缀样本。正确停指没有牺牲交付量，误停指损失一枚。节省毫秒按所有起点累加，使用重复均值，暂不扣控制器。全轨迹分类另列。','band policy n stop_pct two_pct stop_L0 stop_L1 stop_L2plus correct missed_L1 false_stop lost saved_ms net_pct','输入 策略 起点 选1% 选2% L0停% L1停% L≥2停% 正确停 漏停L1 误停 少交付 节省ms 净增%')
 tab(6,'成功率为追加后确实多交付一枚的比例，召回率为所有第三枚机会中被抓住的比例。误加耗时使用同前缀实测差值。','band policy n add_pct added success success_pct wrong wrong_ms miss recall_pct fee_us net_pct','输入 策略 起点 追加% 追加数 成功 成功率% 误加 误加ms 漏判 召回率% 控制µs 净增%')
 tab(7,'单位 tok/s。净值以分段动作耗时加独立测得的同动作在线减预定时间差计算一次。它是同前缀估计。自然请求包含的轨迹变化不在此表中。Oracle 无在线控制器成本。','band policy n rate0 zero_pct rate_net net_pct lo hi native_pct k1 k2 k3','输入 策略 起点 零开销 对P2% 净吞吐 净对P2% 下界% 上界% 净对原生% 选1 选2 选3')
 tab(8,'单位 µs/轮。打平预算为按分段 P2 价格折算的交付价值减去预定动作时间。负预算代表忽略控制器也未追平 P2。','band policy n fee_us lo hi median_us budget_us room_us','输入 策略 起点 实测均值 下界 上界 中位数 打平预算 剩余预算')
 tab(9,'各项均相对于分段 P2。差距按百分点列出，先看无控制成本下的选择损失，再看实测控制损失。','band policy ceiling_pct zero_pct net_pct gap_choice_pp gap_control_pp regret_pp','输入 策略 上限% 零开销% 净增% 选择差距 控制差距 总差距')
 lines+=['## 全轨迹补充','折外非终止轮上的分类计数使用同一条固定三枚轨迹，不估算闭环吞吐。',md(t('full_stops'),'band feature count k1_pct L0_stop_pct L1_stop_pct L2plus_stop_pct correct wrong lost_tokens','输入 特征 轮数 选1% L0停% L1停% L≥2停% 正确停 错误停 少交付'),md(t('full_add'),'band feature count add_pct win win_pct wrong miss recall_pct','输入 特征 轮数 追加% 成功 成功率% 误加 漏判 召回率%'),md(t('increments'),'band task change dAUC lo hi dAP dBrier dBCE','输入 任务 对比 ΔAUC 下界 上界 ΔAP ΔBrier ΔBCE')]
 (d/'TABLES.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':build(Path(sys.argv[1]))
