"""Completion-only supplement. Reads verified summaries without modifying the protocol or the shareable zip."""
import csv,json,math,hashlib,os,datetime,re
from pathlib import Path
r=Path(os.environ['RUN']); out=Path(os.environ['WK']); t=r/'tables'
def rd(p):return json.loads(p.read_bytes())
def table(name):return list(csv.DictReader((t/(name+'.csv')).open()))
def pct(v):return f'{float(v):+.3f}%'
def num(v):return f'{float(v):.3f}'
def interval(x):return f"{pct(x['gain_vs_040_pct'])} [{pct(x['lo95'])}, {pct(x['hi95'])}]"
def same(v,w):assert math.isclose(float(v),float(w),rel_tol=1e-7,abs_tol=1e-7)
done=rd(r/'DONE.json')
assert done['verified'] and (done['ar'],done['speculative'])==(96,864)
assert done['report']==hashlib.sha256((t/'REPORT.md').read_bytes()).hexdigest()
tasks=['MT','GSM','HE','8K','32K'];labels=['MT-Bench','GSM8K','HumanEval','SPEED 8K','SPEED 32K']
eff={(v['model'],v['dataset'],v['arm'],v['metric']):v for v in table('effects')}
agg={(v['model'],v['arm'],v['metric']):v for v in table('aggregate') if v['scope']=='four'}
best={(v['model'],v['metric']):v for v in table('best_observed') if v['scope']=='four'}
rates={(v['model'],v['dataset'],v['arm']):v for v in table('rates')}
arms=['T'+str(n) for n in range(20,61,5)]
L=['# 统一阈值的代价与稳健性','', '每个单元格有 8 个独立题级样本。两卡等权，SPEED 两档先取几何平均，再与其他三个任务等权。','',
'|模型|口径|九档中样本最高点|最高点相对 0.40|0.40 相对最高点的损失|0.35 相对 0.40 与逐项 95% 区间|0.45 相对 0.40 与逐项 95% 区间|','|---|---|---:|---:|---:|---:|---:|']
for m in ['9B','4B','both']:
 for metric in ['decode','e2e']:
  b=best[m,metric];g=float(b['best_gain_vs_040_pct'])
  same(g*100/(100+g),b['loss_040_vs_best_pct'])
  L.append('| '+' | '.join([m if m!='both' else '两模型等权',{'decode':'解码','e2e':'端到端'}[metric],b['observed_best_tau'].replace('|',' / '),pct(g),num(b['loss_040_vs_best_pct'])+'%',*[interval(agg[m,a,metric]) for a in ['T35','T45']]])+' |')
for m in ['9B','4B']:
 for method in arms:
  for metric in ['decode','e2e']:
   y=0
   for task,w in zip(tasks,[.25,.25,.25,.125,.125]):
    z=rates[m,task,method];base=rates[m,task,'T40']
    for i in '01':
     field=metric+'_gpu'+i
     y+=.5*w*math.log(float(z[field])/float(base[field]))
   same(math.expm1(y)*100,agg[m,method,metric]['gain_vs_040_pct'])
L+=['','## 相邻阈值对 0.40 的解码差异','','|模型|任务|阈值|变化与逐项 95% 区间|卡 0|卡 1|每次删一题的范围|胜 / 负 / 平|','|---|---|---:|---:|---:|---:|---:|---:|']
for m in ['9B','4B']:
 for d,label in zip(tasks,labels):
  for a in ['T35','T45']:
   f=eff[m,d,a,'decode']
   L.append('| '+' | '.join([m,label,f['tau'],interval(f),pct(f['gpu0_pct']),pct(f['gpu1_pct']),pct(f['delete_one_min_pct'])+' 至 '+pct(f['delete_one_max_pct']),' / '.join(f[x] for x in ['wins','losses','ties'])])+' |')
L+=['','## 决策和同步','','轮均成本和每轮交付要同时看。同步等待是整轮成本的一部分，不能重复相加。','','|模型|任务|阈值|平均深度|连续接受|交付 / 轮|毫秒 / 轮|判断 / 千 token|等待毫秒 / 千 token|补齐占比|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ['9B','4B']:
 for d,label in zip(tasks,labels):
  for a in arms:
   v=rates[m,d,a]
   L.append('| '+' | '.join([m,label,v['tau'],*[num(v[k]) for k in 'mean_k mean_L delivered_per_round round_ms decisions_per_1k_tokens sync_ms_per_1k_tokens'.split()],num(v['one_more_pct'])+'%'])+' |')
a=table('anchor_check');assert len(a)==96
L+=['','## 收据和限制','', '全批 960 条，包括 96 条新 AR 与 864 条投机请求。资格请求 280 条另计。T40 历史匹配数按输入、输出和决策摘要依次为 '+'、'.join(str(sum(int(x[k]) for x in a))+'/96' for k in ['input_ok','output_ok','policy_ok'])+'。历史耗时未参与汇总。','','短任务聚合审计原来将两模型的第二轮请求数误写成 80。核对冻结题单后，在独立审计副本中按 8 场 × 2 模型 × 10 方法检查 160 条。原始收据、计时和控制器均保持不变。','','分层配对自助法重采样 50,000 次。只报告逐项区间。区间跨零不能证明等效，同批九档最高值有选优偏差。每题只运行一次，结果用于探索，默认阈值仍为 0.40。','']
(out/'SUPPLEMENT.zh.md').write_text('\n'.join(L))
print('PASS independently recomputed aggregate ratios and checked all denominators')
