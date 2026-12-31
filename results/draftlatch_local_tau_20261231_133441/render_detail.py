from pathlib import Path
import csv, json,sys
base=Path(sys.argv[1] if len(sys.argv)>1 else '.')
def load(f):
 with (base/f).open() as h:return list(csv.DictReader(h))
a=json.loads((base/'audit.json').read_text())
points={(r['stage'],r['model'],r['dataset'],r['clock'],r['tau']):r for r in load('split_points.csv')}
sens={(r['stage'],r['clock'],r['tau']):r for r in load('sensitivity.csv')}
stages={p:load(f'tables/{p}_ranking.csv') for p in ['screen','retest']}
gain=lambda v:f'{float(v):+.3f}'
taus=[r['tau'] for r in stages['retest']]
pretty=lambda t:gain(t['gain_pct'])+' ['+gain(t['lower95'])+', '+gain(t['upper95'])+']'
def table(cols,rows):
 return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']+['---:']*(len(cols)-1))+'|\n'+'\n'.join('| '+' | '.join(str(u) for u in r)+' |' for r in rows)+'\n'
def get(p,t,m='Both',k='Mean',c='decode'):
 return points[p,m,k,c,t]
def clock(seconds):
 sec=int(seconds+.5)
 return f'{sec//3600} 小时 {(sec//60)%60:02d} 分 {sec%60:02d} 秒'
out=[]
def add(s):out.append(s)
add('## 复测结果\n\n各档与同组 0.40 比较，单位为百分比。方括号是按题配对的逐项 95% 区间。')
for c in ('decode','e2e'):
 add('### '+('纯解码' if c=='decode' else '端到端'))
 add(table(['τ','双模型综合','9B','4B','4B 32K'],[[t]+[pretty(get('retest',t,m,k,c)) for m,k in [('Both','Mean'),('9B','Mean'),('4B','Mean'),('4B','32K')]] for t in taus]))
add('### 分任务复测')
add(table(['模型','τ','MT-Bench','GSM8K','HumanEval','SPEED 8K','SPEED 32K'],[[m,t]+[gain(get('retest',t,m,k)['gain_pct']) for k in ('MT','GSM','HE','8K','32K')]for m in ('9B','4B') for t in taus]))
add('### 原 56 题和新增 56 题')
add(table(['τ','原题初筛','原题复测','新增题复测','全体复测'],[[t]+[pretty(get(p,t))for p in ('screen','seen','added','retest')]for t in taus]))
add('### 两卡及每次去掉一个基准的稳定性\n\n两卡各自有不同题目，方向差异同时反映题目与负载。SPEED 两档作为一个基准同时去掉。')
add(table(['τ','GPU 0','GPU 1','去 MT','去 GSM','去 HE','去 SPEED'],[[t]+[gain(sens['retest','decode',t][k]) for k in ('gpu0','gpu1','without_MT','without_GSM','without_HE','without_SPEED')]for t in taus]))
add('### 复测多重比较')
add(table(['τ','相对 0.40','同时 95% 区间','与样本第一的差距','与第一无法区分','重采样第一占比'],[[r['tau'],gain(r['gain_pct']),'['+gain(r['lo95_family_pct'])+', '+gain(r['hi95_family_pct'])+']',gain(r['vs_leader_pct']),'是' if int(r['unresolved_vs_leader']) else '否',f"{float(r['bootstrap_top_pct']):.3f}"]for r in stages['retest']]))
add('## 完整初筛曲线\n\n各候选用原分组内 0.40 计时作为分母。0.40 的自身差值按定义为零。初筛独立排序，复测不复用初筛投机耗时。')
add(table(['τ','名次','综合解码 [95%]','9B 解码','4B 解码','4B 32K','综合端到端','GPU 0','GPU 1'],[[r['tau'],r['rank'],pretty(get('screen',r['tau'])),gain(r['gain9B_pct']),gain(r['gain4B_pct']),gain(get('screen',r['tau'],'4B','32K')['gain_pct']),gain(r['e2e_pct']),gain(r['gpu0_pct']),gain(r['gpu1_pct'])] for r in sorted(stages['screen'],key=lambda r:r['tau'])]))
add('## 执行与开销\n\n以下用每个模型的 128 个请求位置汇总，按总交付量和总耗时计算绝对速度，仅用于解释执行差异。主排名按基准等权计算，因此不能用本表两行相除还原。')
add(table(['模型','τ','解码 tok/s','端到端 tok/s','平均深度','接受/轮','交付/轮','ms/轮','判断/千枚'],[[x['model'],x['tau']]+[f'{float(x[k]):.3f}'for k in ('decode_tok_s','e2e_tok_s','depth','accepted','tokens_per_round','wall_ms','calls_per_1k')]for x in load('mechanism.csv') if x['stage']=='retest' and x['dataset']=='Pooled']))
add('### 计时覆盖和共卡负载\n\n每约 10 秒观察一次同一设备上的计算进程。命中表示请求计时区间内至少一次观测到多个进程。邻近命中把区间前后各扩展 10.1 秒，包含直接命中。未命中不能排除短暂共卡，命中也不能量化实际损失。没有据此删题或调整耗时。')
add(table(['阶段','卡','模型','路径','请求','命中','邻近命中'],[[('初筛' if r['stage']=='07_tau' else '复测'),r['gpu'],r['model'],r['method'],r['n'],r['overlaps'],r['nearby']]for r in load('overlap.csv')]))
add('### 阶段用时\n\n初筛与复测用时按上一阶段首次验收至本阶段首次验收计算，含等待、环境复核和恢复间隔，均不作为吞吐分母。')
add(table(['阶段','请求','每卡','墙钟'],[[k,v['count'],v['per_card'],clock(v['phase_sec'])]for k,v in a['stages'].items()]))
add('## 口径与限制\n\n两张本地普通 RTX 4090 各自 TP1、batch 1。single104 使用完整 F1b 置信度历史，取第 m+2 列，严格大于 τ 才继续，m=14 时补到 15。保留原生 NEXTN 单链、FP32 GDN、32 槽 ReplaySSM、BF16 完整 KV、两处 32 路 Split-KV 和 CUDA Graph。贪心、无思考、自然终止，短题上限 1,024，长题上限 4,096。\n\n每卡每任务先汇总 token 和秒数，纯解码排除首包，端到端包含预填充。相对同卡同组 0.40 取倍率，两卡等权几何平均，再将 MT、GSM、HE 各计四分之一，SPEED 两档各计八分之一，两模型再等权几何平均。\n\n按题配对重采样 50,000 次，双轮对话合并，按卡、任务分层，长题再按熵分层。各阈值和模型使用相同题权重。逐项区间使用 2.5% 和 97.5% 分位数，同时区间采用包内对数倍率最大跨度法。跨零不证明等价。题级重采样不能消除外部负载、同题计时偶然波动或先筛后测的选择偏差。新增 56 题也属于开发集。')
(base/'DETAIL.zh.md').write_text('\n\n'.join(out)+'\n')
