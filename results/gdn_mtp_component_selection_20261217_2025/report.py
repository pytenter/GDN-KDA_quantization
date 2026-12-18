from pathlib import Path
import sys,csv,json,statistics,math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(sys.argv[1]); t=root/'tables'
def load(f):return list(csv.DictReader((t/(f+'.csv')).open()))
def val(f):return json.loads((root/f).read_bytes())
d=val('tables/candidate.json');a=d['candidate']or d['best_observed_G']
def fmt(v):
 if v is None or v=='':return '—'
 try:return f'{float(v):.3f}'
 except ValueError:return v
def lookup(name,**kw):return [r for r in load(name)if all(r[k]==str(v)for k,v in kw.items())]
def md(header,rows):
 fmtrow=lambda r:'| '+' | '.join(map(str,r))+' |'
 return '\n'.join([fmtrow(header),fmtrow(['---']*len(header))]+[fmtrow(r)for r in rows])+'\n'
def rid(m):
 return {'lean':'C9-00','linear':'C5-00','lean10':'C9-10','lean11':'C9-11','lean01':'C9-01','linear10':'C5-10','linear11':'C5-11','linear01':'C5-01','risk':'R-now','noadd':'C9-noadd','linno':'C5-noadd','c4no':'C4-S10','c4':'C4-S3','fast':'S-fast','svip-tuned':'S','svip-plus':'S+1','fixed3':'Fixed-dev','dv':'Draft & Verify','specpp':'SpecDec++','ar':'AR'}.get(m,m)
panels=['speed8','speed32']
def band(g):return '8K' if g=='speed8' else '32K'
report=['# GDN 原生 MTP 组件选型与论文规则对照','这轮只做开发集选型。两档各 32 道已经曝光的高熵 open_books。808 道独立题维持封存。每题两次自然生成交换设备。所有增幅先按同卡同题同重复对齐，并在合并时以总交付量除以总时间。区间是选型后的描述性结果。']
cs=lookup('T7_candidates',omit=-1)
w=next(r for r in cs if r['arm']==a)
choice={'no_candidate':'尚无可定型候选。以下以自然吞吐几何均值最高的观察值做诊断。','retain_for_follow_up':'保留候选，建议先补影响决定的最小复验。','prepare_independent_confirmation':'建议进入独立确认准备，本轮不解封。'}[d['status']]
report+=['## 结论',choice,f"重点检查 {rid(a)}。相对同期 S+1，自然解码 8K、32K 分别为 {fmt(100*(float(w['R8'])-1))}%、{fmt(100*(float(w['R32'])-1))}%，同前缀分别为 {fmt(100*(float(w['P8'])-1))}%、{fmt(100*(float(w['P32'])-1))}%。四项均达到 0.99 的内部配置共 {sum(int(r['eligible'])for r in cs)} 个。1% 是工程容差，不能据此证明统计等价。"]
for section,filename in [('1　双因素消融','T1_switch'),('2　预测、成本与提前锁定','T2_predict')]:
 report+=['## '+section,'下表是左项相对右项的吞吐百分比及按原题整簇重采样的 95% 区间。首位开关只改变第 1 枚原本停下的动作，次位开关只改变第 2 枚及以后的当场停止。已决定补一枚时不再追加。']
 rows=load(filename)
 result=[]
 for left,right in dict.fromkeys((r['a'],r['b']) for r in rows):
  line=[rid(left)+' / '+rid(right)]
  for scope in ('natural','prefix'):
   for g in panels:
    r=next(v for v in rows if (v['a'],v['b'],v['scope'],v['group'])==(left,right,scope,g))
    line.append(fmt(r['estimate_pct'])+' ['+fmt(r['lo'])+', '+fmt(r['hi'])+']')
  result.append(line)
 report.append(md(['对照','自然 8K','自然 32K','同前缀 8K','同前缀 32K'],result))
 if filename=='T1_switch':
  report+=['交互以整组 tok/s 的差中差计算，顺序为 (11−10)−(01−00)。',md(['档位','口径','成本','交互 tok/s','区间下界','区间上界'],[[band(r['group']),r['scope'],rid(r['base'])[:2],fmt(r['tps_interaction']),fmt(r['lo']),fmt(r['hi'])] for r in load('T1_interactions')])]
 else:
  report+=['C4 的线上主阈值继承 S3 标定的 0.4，R-now 为 0.5。独立用同样的 9 点网格、逐枚重判及训练侧折外账本复核，C4-S10 在 32K 选择 0.5，在 8K 选择 0.4。此敏感性检查仅涉及训练侧。未来预测和不同停止规则的组合应分别看。']
report+=['## 3　固定候选成本','单位为 ms/轮。前三次无事件墙钟，第 4 次 GPU 分项仅供定位。empty 包含等待，不能把差值解释成纯分类器成本。GPU 分项有包含关系，不能相加。']
for g in panels:
 rows=lookup('T3_cost',group=g)
 report+=[f"### {band(g)}",md(['方法','plain','segment','empty','device','online','读回数','同步 ms','平均 k','实际 N'],[[rid(r['arm'])]+[fmt(r[x])for x in ['plain','segment','empty','device','online','reads','sync','k','N']]for r in rows])]
for label,filename,names,cols in [('4　同前缀','T4_prefix',['tok/s','提交/轮','ms/轮','平均 k','判断数','读回数'],['tps','N','ms','k','checks','reads']),('5　自然生成','T5_natural',['tok/s','平均秒','TTFT 秒','平均长度','触顶数','读回/千 token'],['tps','mean_s','ttft','length','cap','reads_per_1k'])]:
 report+=['## '+label]
 for g in panels:
  rows=sorted([r for r in lookup(filename,group=g) if r.get('scope','main')=='main'],key=lambda r:-float(r['tps']))
  report+=['### '+band(g),md(['方法']+names,[[rid(r['arm'])]+[fmt(r[x]) for x in cols]for r in rows])]
report+=['## 6　稳定性与质量','同前缀只在三来源共同可达的前四个计划位置作主比较。先对重复、来源和题内位置平均，再按题平均 N、T 并相除。保留负提交差，严格子集见 T1_actions.csv。自然请求计入首个非空包之后的时间和交付量。末轮以实际交付为准。四元重复与局部连续重复用于风险筛查。题单没有接入可靠任务判分，不能由输出一致推断正确性。']
for g in panels:
 report+=['### '+band(g),md(['方法','跨卡相同 /32','与 AR 分叉 /64','EOS /64','四元重复 %','局部重复 %'],[[rid(r['arm']),r['swap_equal'],r['different_AR'],r['EOS'],fmt(r['dup4_pct']),fmt(r['local_pct'])]for r in lookup('T5_natural',group=g)])]
report+=['## 7　候选清单','R 代表自然、P 代表同前缀，分母统一为 S+1。G 为两档 R 的几何均值。优先在四项合格且距离最高合格 G 不超过 1% 的方案中比较每千 token 读回数，再考虑成本参数数目与 ID。',md(['方案','R8','R32','P8','P32','G','读回/千 token','未过关项','入选'],[[rid(r['arm'])]+[fmt(r[x])for x in ['R8','R32','P8','P32','G','reads_1k']]+[r['blocked_by'].replace('|','、')or '—',r['chosen']]for r in cs])]
report+=['留一折选中的方案依次为 '+ '、'.join(rid(z)if z else '无'for z in d['chosen_by_fold'])+'。逐折留出结果在 T7_crossfold.csv。',f"### {rid(a)} 的同轮配对",'区间来自按题整簇 bootstrap 10,000 次，种子 446。S-fast 和 S 属于同一篇论文。S+1 是项目消融。AR 仅有自然生成结果。']
pairs=[r for r in lookup('paired',a=a) if r['b']in['fast','dv','specpp','svip-tuned','svip-plus','fixed3','lean','ar']]
report.append(md(['档位','口径','对照','增幅 %','下界','上界','逐题中位 %','胜题'],[[band(r['group']),r['scope'],rid(r['b'])]+[fmt(r[x])for x in ['estimate_pct','lo','hi','median_pct']]+[r['wins']] for r in pairs]))
report+=['## 后续','本轮未访问独立题。只有在配置固定后，下一阶段才考虑在独立题上对 S-fast、Draft & Verify 和 SpecDec++ 各做两档比较，六项检验一起用 Holm 校正。','具体版本和论文差异见 [PAPERS.md](PAPERS.md)。逐题与分支记录见 [receipts](receipts/)，全部表格见 [tables](tables/)。']
(root/'REPORT.md').write_text('\n\n'.join(report)+'\n')
fig,axes=plt.subplots(1,2,figsize=(12,6.7),layout='constrained',sharey=True)
for ax,g in zip(axes,panels):
 for off,scope,col in [(-.14,'natural','#066a7c'),(.14,'prefix','#ce671d')]:
  x=[next(r for r in lookup('paired',a=p['arm'],b='svip-plus',group=g,scope=scope))for p in cs]
  for i,r in enumerate(x):
   y=-i+off;ax.plot([float(r['lo']),float(r['hi'])],[y,y],color=col,alpha=.65)
   ax.scatter(float(r['estimate_pct']),y,color=col,s=22,label=scope if i==0 else None)
 ax.axvline(0,color='#1f2627',lw=.9);ax.axvline(-1,ls=':',color='grey')
 ax.set_title(band(g));ax.grid(axis='y',alpha=.15);ax.legend(loc='best')
 ax.set_yticks([-i for i in range(len(cs))],[rid(v['arm'])for v in cs]);ax.set_xlabel('Change vs S+1 (%)')
fig.suptitle('Qwen3.5-9B   /   Development prompts   /   95% paired bootstrap intervals',weight='bold')
fig.savefig(root/'effects.png',dpi=160);plt.close(fig)
