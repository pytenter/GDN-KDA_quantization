"""Independent audit of serialized evidence. No model, no GPU and no unexposed inputs."""
from shared import *
from collections import Counter,defaultdict
import math,sys
def verify(d,prev):
 bank=read(d/'short.json')
 for a in ['inputs.csv','short.json','models.json','anchors.json','assets.json']:
  assert sha(d/a)==sha(prev/a)
 prior={x['prefix_sha']:x for x in stream(prev/'scan_branches.jsonl.gz') if x['band']=='32K'}
 online={x['prefix_sha']:x for x in stream(prev/'branch_branches.jsonl.gz') if x['band']=='32K'}
 feats={x['prefix_sha']:x for x in stream(prev/'trajectory.jsonl.gz') if x['prefix_sha'] in prior}
 assert set(feats)==set(online)==set(prior) and len(prior)==126
 meta={x['key']:x for x in rows(d/'inputs.csv')}
 result=[];links=[];errors=[]
 def audit(stage,label,count,total,reason=''):
  result.append(dict(stage=stage,check=label,matches=count,denominator=total,remark=reason))
 def direct(z,x):
  f=feats[z['prefix_sha']]
  p=x['choice'];h=[f[k] for k in hist_names];assert h==z['history']
  a,b=f['p1'],f['p2'];cols=[a] if p=='DF0' else [b,a,math.log(a)+math.log(b),min(a,b),(a+b)/2]
  if p=='EF2':cols+=h
  fold=bank[meta[z['key']]['fold']];assert z['key'] in fold['test'] and z['key'] not in fold['train']
  c=1 if p=='DF0' else 2
  mo=fold['models'][p[1:]+'_'+str(c)]
  logit=mo['bias']+sum(w*max(-12,min(12,(v-m)/s)) for w,v,m,s in zip(mo['coef'],cols,mo['mean'],mo['scale'],strict=True))
  expected=1/(1+math.exp(-logit));diff=abs(x['value']-expected)
  errors.append(diff)
  assert diff<5e-5 and x['k']==c+int(expected>fold['cost']['32K']['q'+str(c+1)])
 def summary(x):return [x[k] for k in ('chain','score_sha','state','conv','target_kv','draft_kv','next_seed','L','N','raw_hash')]
 for phase in ('natural','probe','opt','closed'):
  if not (d/(phase+'_requests.csv')).exists():continue
  rec=rows(d/(phase+'_requests.csv'))
  for x in rec:
   assert int(x['a1_equal'])==1
   k=x['key']
   assert meta[k]['ling_sha256']==x['input_sha']
   base=next(y for y in rows(prev/'scan_requests.csv') if y['key']==k)
   assert all(x[i]==base[i] for i in ('input_sha','output_sha','n','end','length'))
  audit(phase,'A1 与历史输出哈希、长度、结束原因',len(rec),len(rec))
  if phase in ('natural','closed'):
   n=0;num=0
   by={int(x['seq']):x for x in rec}
   for s in stream(d/(phase+'_rounds.jsonl.gz')):
    row=by[s['seq']];t=1
    for pos,k,w,l,N,draft,commit,split,a in s['data']:
     assert pos==t and w==k+1 and commit==1 and split==16 and 1<=N<=l+1<=w
     if s['method'] in ('P2','Native2'):assert k==2 and not a
     else:
      j=1 if s['method']=='DF0' else 2
      assert a==[[j,k-j,k]] and k in (j,j+1)
     n+=1;t+=N
    num+=t;assert t==int(row['n'])
   audit(phase,'验证宽度、实际动作与提交计数',n,n,'含尾轮裁剪')
   assert num==sum(int(y['n']) for y in rec)
   continue
  records=list(stream(d/(phase+'_branches.jsonl.gz')))
  smoke=list(stream(d/(phase+'_smoke.jsonl.gz')))
  assert len(smoke)==12 and len(records)==126
  assert sum(z['strict'] for z in records)==124
  assert set(z['prefix_sha'] for z in records)==set(prior)
  check=probs=wall=exact=oldsnap=switch=negative=0
  val=[];decisions=Counter();forced=Counter()
  for z in records+smoke:
   assert z['ok'];p=z['prefix_sha']
   samples=z['branches']
   if 'receipt' in z:
    q=prior[p];old=online[p]
    oldsnap+=q['snapshot']==z['snapshot']
    assert z['turn']==q['turn'] and z['pos']==q['pos']
    refs={x['k']:x for x in q['branches'] if x['kind']=='check' and x['code']=='Q'}
    prob={x['policy']:x for x in old['branches'] if x['kind']=='qualification'}
    for x in samples:
     if x['kind']=='wall':wall+=1
     if x['kind']=='check' and 'cpu_error' in x:direct(z,x)
     if x['value'] is not None:
      y=prob[x['choice']]
      assert x['value']==y['value']
      if x['actions']:assert x['actions'][0][1]==y['actions'][0][1]
      if x['forced']==None:assert x['k']==y['k']
      probs+=1
     assert x['width']==x['ext']==x['k']+1
     if phase=='opt':assert x['launched']==x['width']
     assert x['N']==refs[x['k']]['N'] and x['raw_hash']==refs[x['k']]['raw_hash']
     if x['kind']=='check':
      check+=1;val.append(x['ref']['rel_l2'])
      assert summary(x)==summary(refs[x['k']]),(phase,z['key'],z['pos'],x.get('policy'),x['k'])
      exact+=1
    links.append(dict(phase=phase,key=z['key'],pos=z['pos'],prefix_sha=p,prior_physical_match=int(q['snapshot']==z['snapshot']),effective_match=1,strict=int(z['strict']),receipt=z['receipt']))
   if phase=='opt':
    for x in samples:
     if x['kind']!='check' or x['replacement'] or x['gate'] is None:continue
     decisions[x['n']-1==x['k'] and 'full' or 'middle' if x['n']>1 else 'first']+=1
     if x['forced'] is not None:forced[x['gate'],x['k']]+=1
    for a,b in zip(samples,samples[1:]):
     if a['forced']==2 and b['forced']==3 or a['forced']==3 and b['forced']==2:switch+=1
    negative+=sum(a['replaced'] for a in z.get('negative',[]))
  assert max(val)<1e-4
  audit(phase,'完整正式配对分支',wall,124*(54 if phase=='probe' else 39))
  audit(phase,'相同前缀概率与阈值决定',probs,probs,'含强制动作前的原决定')
  audit(phase,'有效状态及候选、logits、KV、卷积和下一轮种子',exact,check,'独立递推最大相对 L2 %.6g'%max(val))
  audit(phase,'跨进程物理快照摘要',oldsnap,126,'仅作旁证，含非活动缓冲')
  audit(phase,'剩余 1 或 3 枚的尾部检查',sum(z['remaining']<=4 for z in records),2,'不进入计时')
  if phase=='opt':
   assert all(forced[k,i] for k in 'HMO' for i in [2,3]) and len(decisions)==3 and negative==12
   audit(phase,'相邻切换测试',switch,switch,'同前缀独立恢复，含两个方向')
   audit(phase,'拒绝后更换后缀',negative,12,'每例另核对三种优化')
   for name,n in decisions.items():audit(phase,'接受模式 '+name,n,n)
 write(d/'T9_correctness.csv',result);write(d/'links.csv',links)
 assert all(x['matches']==x['denominator'] for x in result if '物理' not in x['check'])
 put(d/'audit.json',dict(cpu_predictions=len(errors),max_abs=max(errors),release='P3.2a',starts=len(prior)))
 print('checks',len(result),'cpu',len(errors),max(errors),'snapshots',sum(r['prior_physical_match'] for r in links))
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
