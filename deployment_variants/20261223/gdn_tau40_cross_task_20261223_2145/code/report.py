"""Paper tables and paired cross-task analysis, after the raw-data audit."""
from independent import read,rd,run
import sys,os,json,hashlib,csv,shutil,collections,itertools,datetime,math,gzip
from pathlib import Path
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def wj(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def csvout(p,rs):
 with p.open('w',newline='')as f:
  c=csv.DictWriter(f,fieldnames=list(rs[0]));c.writeheader();c.writerows(rs)
def fmt(n):return f'{float(n):.3f}'
def pct(n):return f'{float(n):+.3f}%'
def table(head,rows):
 return ['| '+' | '.join(head)+' |','|:--|'+'--:|'*(len(head)-1)]+['| '+' | '.join(z)+' |'for z in rows]+['']
def tex(title,head,rows):
 def t(s):return s.replace(' & ',r' \& ').replace('%',r'\%').replace('_',r'\_').replace('−','-').replace('—','--').replace('×',r'$\times$')
 def row(s):return ' & '.join(map(t,s))+r' \\'
 return [r'\begin{table*}[htbp]',r'\centering',r'\caption{'+title+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{l'+'r'*(len(head)-1)+'}',r'\toprule',row(head),r'\midrule']+[row(x)for x in rows]+[r'\bottomrule',r'\end{tabular}}',r'\end{table*}','']
names={'ar':'AR','linearTau11':'TAU40','svip-tuned':'SVIP','svip-h16':'S-fast','v3':'Utility-V3','dv':'Draft & Verify','specpp':'SpecDec++','Fixed-CV1-8':'Fixed-CV1-8'}
names.update({'fixed'+str(i):'Fixed-'+str(i) for i in range(1,9)})
task={'MT':'MT-Bench','GSM':'GSM8K','HE':'HumanEval'}
core=['Fixed-CV1-8','svip-tuned','svip-h16','v3']
order=['ar']+list(names)[8:]+['Fixed-CV1-8','dv','specpp','svip-tuned','svip-h16','v3','linearTau11']
cells=[(m,d) for m in ['9B','4B'] for d in task]
def make(base):
 pub=base/'public';pub.mkdir(exist_ok=True)
 ind=run(base);wj(base/'independent.json',ind)
 data=read(base/'gpu0.csv')+read(base/'gpu1.csv')
 effects=read(base/'stats/effects.csv')
 ef={(r['model'],r['dataset'],r['metric'],r['baseline']):r for r in effects}
 rates={(r['model'],r['dataset'],r['arm']):r for r in read(base/'stats/rates.csv')}
 fo=read(base/'stats/folds.csv')
 lines=['# Qwen3.5 的 TAU40 跨任务短输入实测',''];latex=[]
 def ci(r):
  return pct(r['gain_pct'])+' ['+fmt(r['lo95'])+', '+fmt(r['hi95'])+']'
 def label(m,d):return m+' '+task[d]
 def effect(r):
  s='区间跨零' if float(r['lo95'])<=0<=float(r['hi95']) else '正向' if float(r['lo95'])>0 else '负向'
  if float(r['gpu0_pct'])*float(r['gpu1_pct'])<0:s+='，两卡反向'
  return s
 for metric,title,english in [('decode','首包后解码','Decode'),('e2e','端到端','End-to-end')]:
  lines+=['## '+title+'相对收益','']
  head=['模型与任务','TAU40 tok/s']+[names[a] for a in core]
  body=[[label(m,d),fmt(rates[m,d,'linearTau11'][metric+'_tps'])]+[ci(ef[m,d,metric,a]) for a in core] for m,d in cells]
  lines+=table(head,body)
  lines+=['单元格为相对基线的收益与逐项 95% 区间，方括号内单位为百分比。各卡先求比，再取两卡等权几何平均。绝对吞吐用总 token 数除以总秒数。','']
  latex+=tex(english+' throughput and paired TAU40 gains in percent with 95 percent intervals.', ['Model / task','TAU40 tok/s']+head[2:],body)
 lines+=['**实测范围**　32 道 GSM8K、32 道 HumanEval、16 场 MT-Bench 双轮对话，每模型 96 个输入、每输入 15 条实际路径。全部 2,880 次请求使用自然 EOS 或 1,024 枚上限。每个模型在两张 RTX 4090 独立执行 TP1、batch 1。','',
 '## 逐项判断','']
 support=[]
 for a in core:
  for c in ['decode','e2e']:
   subset=[ef[m,d,c,a] for m,d in cells]
   counts=[sum(float(r[k])>0 for r in subset)for k in ['gain_pct','lo95']]
   support.append([names[a],'解码' if c=='decode' else '端到端',str(counts[0]),str(counts[1]),str(sum(float(r['hi95'])<0 for r in subset)),str(sum('跨零' in effect(r)for r in subset)),str(sum('反向' in effect(r)for r in subset))])
 lines+=table(['对照','指标','点估计为正','区间全正','区间全负','区间含零','卡间反向'],support)
 lines+=['上述计数的分母均为六个模型与任务组合。样本为小规模先导，区间未做多重比较校正，不能据此推断全局优胜。','']
 for metric,title,english in [('decode','首包后纯解码','Decode'),('e2e','端到端','End-to-end')]:
  head=['方法']+[label(m,d)for m,d in cells]
  body=[[names[a]]+[fmt(rates[m,d,a][metric+'_tps']) for m,d in cells] for a in order]
  lines+=['## '+title+'吞吐量（tok/s）','']+table(head,body)
  latex+=tex(english+' throughput in tokens per second. Fixed-CV is an out-of-fold estimate.', ['Method']+head[1:],body)
  for group,keys in [('其余基线',['ar','dv','specpp']),('主对照',core)]:
   rows=[]
   for m,d in cells:
    for a in keys:
     r=ef[m,d,metric,a]
     rows.append([label(m,d),names[a],ci(r),pct(r['gpu0_pct']),pct(r['gpu1_pct']),'/'.join(r[t] for t in ['wins','ties','losses']),effect(r)])
   lines+=['### '+title+'对比'+group,'']+table(['模型与任务','对照','增益 [95% 区间]','卡 0','卡 1','题胜/平/负','判断'],rows)
   latex+=tex(english+' gains by device and paired subject counts.',['Model / task','Reference','Gain [95 percent CI]','GPU 0','GPU 1','W/T/L'],[r[:-1]for r in rows])
 lines+=['## 四折折外固定深度','']
 picks={(r['model'],r['dataset'],r['fold']):r['k'] for r in fo}
 picktable=[[label(m,d)]+[picks[m,d,str(i)]for i in range(4)] for m,d in cells]
 lines+=table(['模型与任务','折 0','折 1','折 2','折 3'],picktable)
 latex+=tex('Native fixed depths selected on the other three folds.',['Model / task','Fold 0','Fold 1','Fold 2','Fold 3'],picktable)
 lines+=['24 个折中有 '+str(sum(v=='8' for v in picks.values()))+' 个选择了搜索上界 8。仅在 1 到 8 之间选择，未检验更大深度。折外对照复用每题对应的真实固定深度计时，不新增请求。','']
 desc=[];decomp=[]
 for m,d in cells:
  inputs=[x for x in data if x['model']==m and x['dataset']==d]
  blocks={}
  for arm in order:
   part=[x for x in inputs if x['method']==('fixed'+picks[m,d,x['fold']] if arm=='Fixed-CV1-8' else arm)]
   assert len(part)==32
   blocks[arm]=part
   def sm(k):return sum(float(z[k] or '0')for z in part)
   vals=[int(z['input_tokens'])for z in part];nr=int(sm('rounds'));valid=nr>0
   desc.append(dict(model=m,dataset=d,arm=arm,requests=len(part),virtual=int(arm=='Fixed-CV1-8'),min_input=min(vals),mean_input=sum(vals)/len(vals),max_input=max(vals),output_tokens=int(sm('output_tokens')),capped=sum(z['stop']=='length'for z in part),ttft_ms=1000*sm('ttft')/32,verify_count=int(sm('verify_count')) if valid else '',rounds=nr if valid else '',mean_k=sm('proposed')/nr if valid else '',mean_L=sm('accepted')/nr if valid else '',delivered=sm('decode_tokens')/nr if valid else '',ms_round=sm('decode_seconds')*1000/nr if valid else '',decisions_round=sm('decisions')/nr if valid else '',readbacks_round=(sm('decisions')+sm('feedback_reads'))/nr if valid else '',readback_us=sm('sync_ns')/1000/nr if valid else '',one_more=sm('one_more')/nr if arm=='linearTau11' else '',depth_counts=' '.join(str(sum(int(z['depth_hist'].split()[k]) for z in part))for k in range(15)) if valid else ''))
  for arm in core+['specpp','dv']:
   ratios=[]
   for g in ('0','1'):
    def v(a,col):return sum(float(x[col]) for x in blocks[a] if x['gpu']==g)
    t='linearTau11';u=v(arm,'rounds')/v(t,'rounds');w=v(t,'decode_seconds')/v(arm,'decode_seconds')*u
    ratios.append((u,w))
   a,b=(math.sqrt(l*r) for l,r in zip(*ratios))
   gain=100*(a/b-1);assert abs(gain-float(ef[m,d,'decode',arm]['gain_pct']))<1e-8
   decomp.append(dict(model=m,dataset=d,arm=arm,delivery_pct=100*(a-1),round_time_pct=100*(b-1),gain_pct=gain))
 csvout(pub/'diagnostics.csv',desc);csvout(pub/'decomposition.csv',decomp)
 lines+=['## 实际输入与自然结束','']
 lines+=table(['模型与任务','最短输入','平均输入','最长输入','总输出','触顶 / 32','平均首包 ms（TAU40）'],[[label(r['model'],r['dataset'])]+[fmt(r[k])for k in ('min_input','mean_input','max_input','output_tokens','capped','ttft_ms')]for r in desc if r['arm']=='linearTau11'])
 lines+=['## 收益来源','', '相同输出下，解码吞吐比等于交付量比除以轮时比。下表在同卡内拆分，跨卡用几何平均。轮时计入首包后全部开销，用解码秒数除以产生输出的验证轮数。耗时增加会抵消交付量的增加。','']
 body=[[label(x['model'],x['dataset']),names[x['arm']]]+[pct(x[k])for k in ['delivery_pct','round_time_pct','gain_pct']] for x in decomp if x['arm'] in core]
 lines+=table(['模型与任务','对照','交付/轮变化','轮时变化','解码收益'],body)
 latex+=tex('Paired changes in delivered tokens, decode time per emitting round and throughput.',['Model / task','Reference','Tokens/round','Time/round','Gain'],body)
 for m,d in cells:
  lines+=['### '+label(m,d),'']
  body=[[names[r['arm']]]+[fmt(r[k]) for k in ['mean_k','mean_L','delivered','ms_round','decisions_round','readbacks_round','readback_us']]+[str(r['rounds'])] for r in desc if r['model']==m and r['dataset']==d and r['arm']!='ar']
  lines+=table(['方法','草稿/轮','接受/轮','交付/轮','ms/轮','判断/轮','读回/轮','读回 µs/轮','轮数'],body)
  latex+=tex(label(m,d)+' speculative behavior.',['Method','Depth','Accepted','Delivered','ms/round','Decisions','Reads','Read us','Rounds'],body)
  for x in decomp:
   if x['model']==m and x['dataset']==d and x['arm'] in core and x['gain_pct']<0:
    lines+=['相对 '+names[x['arm']]+'，每轮交付变化 '+pct(x['delivery_pct'])+'，轮时变化 '+pct(x['round_time_pct'])+'。'+('轮时增加超过了每轮交付的变化。' if x['round_time_pct']>0 else '每轮交付的降幅超过轮时的降幅。')+'','']
 q=rd(base/'checks/qualification.json')
 lines+=['## 对齐、资格与局限','',f'共核验 {ind["n"]:,} 个请求、{ind["rounds"]:,} 个有交付的验证轮和 {ind["packets"]:,} 个流式包。同卡普通解码参考有 192 条，其余 2,688 条投机请求的有效输出、长度、停止原因、模板输入均与对应参考一致。第一包均为一枚。MT 第二轮绑定同卡本批 A1 的第一轮完整输出摘要，采用模型自身模板重建。','',
 '原生固定路径按真实深度运行。各阶段使用非思考模板、贪心、seed 1、TP1、batch 1、FP32 GDN、32 槽 ReplaySSM、BF16 完整 KV。目标验证与草稿延伸使用 32 路分组 Split-KV 和 CUDA Graph。所有短输入迁移 speed8 冻结规则。TAU40 使用原 F1b、逐项扣除 0.4 的累计边际分数、平局取短、提前锁定和一步补齐。其他方法复用其原有规则，未重新拟合。','',
 '每次请求重置历史与反馈。读回耗时含主机等待，不能直接解释为控制器计算耗时。连续接受数是验证计数，到达 EOS 或触顶时按实际交付裁剪，因此接受数加一未必等于实际交付。固定深度 1 至 8 均独立执行，折外对照按题汇总同一会话两轮，按三折解码总吞吐选深，端到端沿用该深度。','',
 '按任务、卡、折分层，以完整题或会话为单位，两个模型及其全部方法共用每次题权重，PCG64 种子 446，配对重采样 10,000 次，每次重新折外选深。独立复算从分包和逐轮记录重建汇总，最大绝对差为 '+format(ind['max_absolute_error'],'.3g')+'。','',
 'GSM8K 两种来源的 1,319 条规范化题面依次相同，已避开历史 256 题及 16 条预热。现有可检索目录中未找到另外两个任务既往面板的直接重叠证据，历史使用情况无法完全排除。短输入和小样本限制外推。本实验不测答题正确率或代码功能。HumanEval 仅做聊天生成测速，未执行生成代码。','',
 '### 资格短测（不计入正式速度）','']
 lines+=table(['模型与卡','请求','验证轮','首拒','部分接受','全接受','合并轮','Spec 判断','TAU40 判断'],[[k]+[str(x[v]) for v in ['req','rounds','first','partial','full','flush','classifier','price_check']]for k,x in sorted(q.items())])
 counts=[]
 for f in sorted((base/'ops').glob('worker*.jsonl')):
  for msg in f.read_text().splitlines():
   tmp=json.loads(msg)
   if tmp['event']=='exit' and tmp['rc']!=0:counts.append(tmp)
 note=['# 运行异常与处理','', '初次准备时，4B 清单使用无修订后缀的模型名。按原 P2 的规则核对模型名并校验所有权重文件后，重新在独立目录准备。预检阶段调整了配置 JSON 序列化比对、资格检查数量和固定路径字段核对，未改动控制器。','',
 '双卡工作进程记录的正式引擎非零退出数为 '+str(len(counts))+'。失败记录保留于私有批次。','']
 note.extend(str(r)for r in counts)
 if (base/'checks/extra-notes.md').exists():note+=['',(base/'checks/extra-notes.md').read_text()]
 lines+=['[运行记录和异常](ANOMALIES.md) · [复算说明](REPRODUCE.md) · [逐方法运行指标](diagnostics.csv) · [配对增益](stats/effects.csv)','']
 (base/'REPORT.md').write_text('\n'.join(lines))
 (base/'tables.tex').write_text('\n'.join(latex))
 (base/'ANOMALIES.md').write_text('\n'.join(note))
 (base/'REPRODUCE.md').write_text((base/'code/REPRODUCE.md').read_text())
 for name in ['ANOMALIES.md','REPORT.md','REPRODUCE.md','tables.tex','gpu0.csv','gpu1.csv','independent.json','audit_raw.json','jobs.csv','selection.csv','queue.json','history.json','checks/qualification.json','ops/weights.log']:
  shutil.copyfile(base/name,pub/Path(name).name)
 shutil.copytree(base/'stats',pub/'stats',dirs_exist_ok=True)
 shutil.copyfile(base/'code/independent.py',pub/'independent.py')
 protocol=rd(base/'protocol.json');protocol.pop('devices')
 for model in protocol['models'].values():
  model['mtp_hash']=hashlib.sha256(json.dumps(model.pop('mtp'),sort_keys=True).encode()).hexdigest()
 wj(pub/'parameters.json',protocol)
 (pub/'CHECKSUMS.sha256').write_text(''.join(sha(p)+'  '+str(p.relative_to(pub))+'\n'for p in sorted(pub.rglob('*')) if p.is_file() and p.name!='CHECKSUMS.sha256'))
if __name__=='__main__':make(Path(sys.argv[1]).resolve())
