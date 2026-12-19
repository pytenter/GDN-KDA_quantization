"""Make three-decimal reader tables. All inputs retain raw precision."""
from src.shared import rows,read
from pathlib import Path
import sys
def fmt(x):
 if x=='' or x is None:return '—'
 if isinstance(x,str) and not x[0].isdigit() and x[0] not in '.-':return x
 return f'{float(x):.3f}'
def interval(r,a='low',b='high'):
 if not r[a]:return '—'
 return f"[{float(r[a]):+.3f}, {float(r[b]):+.3f}]"
def table(headers,lines):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|']+['| '+' | '.join(row)+' |' for row in lines])
def make(d):
 parts=['# KDA P3.2d 逐项实验结果','增益单位为 %。区间以提示为抽样单位，在高、低熵各 8 题内部有放回重采样 10,000 次。三项 Joint 对比分别给出普通 95% 区间和 Bonferroni 98.333% 区间。单次计时值、原始 token 数和请求计数见各表对应的 CSV。']
 def add(t,f,headers,fn):
  src=rows(d/f)
  block='## '+t+'\n\n'+table(headers,[fn(r) for r in src])+'\n\n[完整数据]('+f+')'
  parts.append(block)
 def vals(r,s):return [fmt(r[k]) for k in s.split()]
 def comp(r):
  return [r['method']+' / '+r['control'],fmt(r['gain']),interval(r),interval(r,'corrected_low','corrected_high'),r['wins']+'/'+r['ties']+'/'+r['losses'],fmt(r['extra_us_per_round']),fmt(r['extra_us_per_token'])]
 def behavior(r):return [r['method']]+vals(r,'k1 k2 k3 accepted delivery calls_round calls_1k')
 decision=['方法','k=1 %','k=2 %','k=3 %','接受/轮','交付/轮','判断/轮','判断/千枚交付']
 pair=['比较','吞吐增益 %','95% 区间','校正区间','胜/平/负题数','额外 µs/轮','额外 µs/交付']
 add('表 1　32K 严格同前缀回放','T1_replay.csv',['方法','tok/s','相对 P2 %','相对 DF0 %','相对 OF1 %','ms/轮','交付/轮','控制器 µs/轮'],lambda r:[r['method']]+vals(r,'decode_tps vs_P2 vs_DF0 vs_OF1 ms delivery overhead_us'))
 parts.append('P1 与 P3 仅用于成本归因。控制器成本采用同起点、同次重复、相同实际深度的预定执行作差，包含动作读回和准备重叠。P1、P2、P3 与自身相减得到零。')
 add('回放动作','replay_behavior.csv',decision,behavior)
 add('回放配对','replay_pairs.csv',pair,comp)
 for name in ('32K','8K'):
  if not (d/('T2_'+name+'.csv')).exists():continue
  add('表 2　'+name+' 自然生成','T2_'+name+'.csv',['方法','解码 tok/s','整题 tok/s','相对 P2 %','95% 区间','ms/轮','交付/轮','EOS/上限'],lambda r:[r['method']]+vals(r,'decode_tps e2e vs_P2')+[interval(r)]+vals(r,'ms delivery')+[r['EOS']+'/'+r['cap']])
  add('表 3　'+name+' 组件消融','T3_'+name+'.csv',['方法','首枚早停','追加第三枚','解码 tok/s','相对 P2 倍数','95% 区间（倍）'],lambda r:[r['method'],r['early'],r['third']]+vals(r,'decode_tps speedup')+['['+fmt(r['low_x'])+', '+fmt(r['high_x'])+']'])
  add('表 4　'+name+' 逐轮行为','T4_'+name+'.csv',decision,behavior)
  add('表 5　'+name+' 配对差异','T5_'+name+'.csv',pair,comp)
  parts.append('额外耗时为左侧减右侧。自然生成路径的平均轮耗时包含真实调度变化。不同策略的轮数会变化，控制器自身的额外开销仅用同前缀回放归因。')
  add(name+' 逐题敏感性','T5_'+name+'.csv',['比较','题级中位数 %','逐题删一最小值 %','逐题删一最大值 %','整题增益 %','整题 95% 区间'],lambda r:[r['method']+' / '+r['control']]+vals(r,'median_prompt omit_min omit_max e2e_gain')+[interval(r,'e2e_low','e2e_high')])
  for f,tag in [('rep','重复'),('fold','折'),('entropy','熵'),('key','题目')]:
   by={}
   for row in rows(d/(name+'_groups.csv')):
    if row['by']==f:by.setdefault(row['label'],{})[row['method']]=float(row['decode_tps'])
   lines=[]
   for l,g in sorted(by.items()):
    lines.append([l]+[fmt(g[k]) for k in ('P2','DF0','OF1','Joint')]+[fmt((g['Joint']/g[m]-1)*100) for m in ('P2','DF0','OF1')])
   parts.append('### '+name+' 按'+tag+'拆解的纯解码吞吐\n\n'+table([tag,'P2','DF0','OF1','Joint','对 P2 %','对 DF0 %','对 OF1 %'],lines))
  parts.append('[每项比较与删一复算]('+name+'_sensitivity.csv) · [分组分子和分母]('+name+'_groups.csv)')
 if (d/'32K_gate.json').exists() and not read(d/'32K_gate.json')['activate_8K']:parts.append('8K 未达到启动条件。没有 8K 正式请求。')
 (d/'TABLES.md').write_text('\n\n'.join(parts)+'\n')
if __name__=='__main__':make(Path(sys.argv[1]))
