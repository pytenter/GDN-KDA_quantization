from pathlib import Path
import csv,json,sys
base=Path(sys.argv[1])
read=lambda p:list(csv.DictReader(p.open()))
data=read(base/'analysis/effects_both.csv')
assert len(data)==180
lookup={(r['model'],r['dataset'],r['metric'],r['baseline']):r for r in data}
name={'MT':'MT-Bench','HE':'HumanEval','GSM':'GSM8K','svip-tuned':'SVIP','svip-h16':'S-fast','v3':'Utility-V3','dv':'Draft & Verify','specpp':'SpecDec++','linearTau11':'TAU40','Fixed-CV1-8':'折外固定','ar':'AR'}
pairs=[(m,d) for m in ['9B','4B']for d in ['MT','GSM','HE']]
cv='Fixed-CV1-8'
def pct(v):return f'{float(v):+.3f}%'
def fmt(v):return f'{float(v):.3f}'
def ci(r,j):return pct(r[j+'_gain_pct'])+' ['+fmt(r[j+'_lo95'])+', '+fmt(r[j+'_hi95'])+']'
rep=json.loads((base/'analysis/replication.json').read_bytes())
assert rep['total_pairs']==2880
keys=rep['changed']
mismatch=any(keys.get(i,0)for i in ('input_sha256','output_sha256','history_sha256','output_tokens','stop'))
out=['# Qwen3.5 跨任务复测','']
out+=['两轮各 2,880 次请求，均按同一批题、同一卡、同一顺序执行。所有投机输出均在各自轮次内逐 token 对照同卡 AR。两轮相同题目只算一份样本。','']
if mismatch:out+=['**存在跨轮输入或输出差异，请查看逐请求差异表，暂不归因于计时波动。**','']
else:out+=['两轮的 2,880 对请求输入、输出、长度与停止原因相同。','']
out+=['跨轮逐轮动作、接受长度或提交路径不同的请求为 '+str(len(rep['round_trace_differences']))+' 条。24 个折中重新选出的固定深度有 '+str(rep['repeat_fold_changes'])+' 个变化。','']
def tbl(h,b):
 out.extend(['| '+' | '.join(h)+' |','|:---|'+'---:|'*(len(h)-1)]+['| '+' | '.join(y)+' |'for y in b]+[''])
for metric,caption in [('decode','纯解码'),('e2e','含预填充的端到端')]:
 out+=['## '+caption+'对折外固定深度','']
 b=[]
 for m,d in pairs:
  r=lookup[m,d,metric,cv]
  b.append([m+' '+name[d],fmt(r['first_tau_tps']),ci(r,'first'),fmt(r['repeat_base_tps']),fmt(r['repeat_tau_tps']),ci(r,'repeat'),fmt(r['change_pp'])])
 tbl(['模型与任务','首轮 TAU40','首轮收益 [95% 区间]','复测固定','复测 TAU40','复测收益 [95% 区间]','差值（百分点）'],b)
 out+=['吞吐单位为 tok/s，区间单位为百分比。每轮按三折选择深度，留出一折计时。按 GPU 和折分层，以题或两轮对话为单位，配对重采样 10,000 次并重选深度。跨卡先分别求比，再取等权几何平均。','']
 out+=['### 复测中 TAU40 对其他方法的'+caption+'收益','']
 targets=['dv','specpp','svip-tuned','svip-h16','v3','ar']
 tbl(['任务']+[name[t]for t in targets],[[m+' '+name[d]]+[pct(lookup[m,d,metric,t]['repeat_gain_pct'])for t in targets]for m,d in pairs])
out+=['## 复测中其他方法对折外固定的纯解码收益','']
v={(r['model'],r['dataset'],r['method']):r for r in read(base/'repeat/vs_cv.csv') if r['metric']=='decode'}
targets=['dv','specpp','svip-tuned','svip-h16','v3','linearTau11']
tbl(['任务']+[name[t]for t in targets],[[m+' '+name[d]]+[pct(v[m,d,t]['gain_pct'])for t in targets]for m,d in pairs])
out+=['## 计时与审计','',
'固定深度使用原生图。动态方法在分段图上真实读取停止动作。各方法从首个非空流式包到结束计时，扣除首包一枚。端到端计时包含预填充。等待 GPU 的时间可能包含先前发出的草稿计算，不能直接解释为控制器净成本。','',
'重叠调度会提前发射下一轮。额外调度没有作为交付 token 计入。逐轮统计取实际产出轮。各引擎首条普通解码缺少独立预热计数，未用于累计计数差分。所有方法的真实输出保留在授权服务器。','',
'只测短输入生成速度。MT-Bench 共 16 场双轮对话，GSM8K、HumanEval 各 32 题。未执行生成代码。未用封存题。两次测量共用题目与方法顺序，不能排除持久顺序效应。各项区间未校正多重比较。','',
'[首轮全表](first/public/REPORT.md) · [复测全表](repeat/public/REPORT.md) · [完整增益与区间](analysis/effects_both.csv) · [逐请求差异](analysis/paired_requests.csv) · [各方法对折外固定](repeat/vs_cv.csv) · [收益分解](repeat/audit_rank.csv)']
(base/'COMPARISON.md').write_text('\n'.join(out)+'\n')
