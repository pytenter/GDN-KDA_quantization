from panel_stats import *
def p3():
 ps=inputs('high');rows=natural(X/'out','hi',ps);ar=natural(X/'out','ar',ps)
 assert len(rows)==1152 and len(ar)==64 and all({r['device'] for r in v}=={0,1} for v in groupby(rows,'key','m').values())
 decompose(rows,'P3',[m for m in hi if m!='lean'])
 save('P3_AR',({k:v for k,v in r.items()if k!='ids'} for r in ar))
 repeat=[];power=[];aux=[];div=[]
 for (g,),s in groupby(rows,'group').items():
  for (k,m),q in groupby(s,'key','m').items():
   repeat.append(dict(group=g,key=k,m=m,same=q[0]['h']==q[1]['h'],first_div=first(q[0]['ids'],q[1]['ids'])))
  for (k,i),t in groupby(s,'key','rep').items():
   a=next(q for q in t if q['m']=='lean')
   for q in t:
    if q['m']=='lean':continue
    div.append(dict(group=g,key=k,rep=i,dev=a['device'],b=q['m'],first_div=first(a['ids'],q['ids']),end_a=a['length'],end_b=q['length']))
  keys=sorted(set(x['key'] for x in s));t=groupby(s,'key','m')
  def agg(m):return np.array([[sum(x[z]for x in t[k,m])for z in ['n','t']]for k in keys])
  for m in ['double','v3','svip-tuned']:power.append(plan_power(g,'natural',m,agg('lean'),agg(m)))
  for a,b in [('stats','double'),('lean','stride'),('lean','svip-tuned')]:aux.append(dict(group=g,a=a,b=b,**pairs(agg(a),agg(b))))
 save('P3_repeat',repeat);save('P3_risk',div);save('P3_power_natural',power);save('P3_secondary',aux)
def parser():
 sys.path.insert(0,str(root/'deployment_variants/20261208/table1_gpqa_livecodebench'))
 sys.path.insert(0,str(X.parent/'gdn_mtp_v3_component_ablation_20261216/deps'))
 from gpqa_grade import answer_letter,final_text,VERSION
 import gpqa_grade,protocol
 from tokenizers import Tokenizer
 path=X.parent/'gdn_query_state_reader_20261213T0556Z/model-meta/tokenizer.json'
 assert sha(path.read_bytes())==read(Y/'partition.json')['tokenizer']
 tok=Tokenizer.from_file(str(path))
 store(Y/'scorer.json',dict(scorer=VERSION,code={Path(o.__file__).name:sha(Path(o.__file__).read_bytes())for o in [protocol,gpqa_grade]},tokenizer=sha(path.read_bytes()),rule='no thinking; append generated text to existing </think> in chat template before final_text; preserve last delimiter'))
 return tok,answer_letter,final_text
def p4():
 ps=inputs('gp');rows=natural(X/'out','gp',ps)+natural(X/'out','gpar',ps)
 assert len(rows)==192 and len(groupby(rows,'key','m'))==192
 tok,letter,final=parser()
 gold=read(X/'private/gpqa-gold.json');r0=[];scores=[];changes=[]
 for r in rows:
  k=r['key'];ids=r['ids'];text=tok.decode(ids[:-1] if ids[-1] in (248044,248046) else ids,skip_special_tokens=False)
  guess=letter(final('</think>'+text))
  r.update(predicted=guess,correct=int(gold[k]==guess),invalid=int(not guess),inputs=ps[k]['prompt_tokens'])
  r0.append({k:v for k,v in r.items() if k not in ('ids','predicted')})
  store(X/'private/graded'/k/(r['m']+'.json'),dict(output=r['h'],text=text,predicted=guess,gold=gold[k],correct=r['correct']))
 table=groupby(rows,'key','m')
 for m in quality:
  cmp=[]
  for k in sorted(ps):
   a,=table[k,m];b,=table[k,'ar']
   assert a['device']==b['device'] and a['input_sha256']==b['input_sha256']
   cmp.append([a['correct'],b['correct'],a['h']==b['h'],a['invalid'],a['finish']=='length',a['length']])
   if a['h']!=b['h']:changes.append(dict(key=k,m=m,ar=b['correct'],correct=a['correct'],output=a['h'],reference=b['h'],first=first(a['ids'],b['ids'])))
  a,b,e,u,l,L=np.array(cmp).T
  W=weights(len(a));w,v=interval(W@a/len(a));lo,up=interval(W@(a-b)/len(a))
  scores.append(dict(m=m,n=len(a),correct=int(a.sum()),acc=a.mean(),acc_lo=w,acc_hi=v,invalid=u.sum(),limit=l.sum(),same=e.sum(),same_pct=e.mean()*100,ar_to_wrong=sum(a<b),ar_to_right=sum(a>b),d=(a-b).mean(),lo=lo,hi=up,length=L.mean()))
 save('P4_cases',r0);save('P4_quality',scores);save('P4_divergence',changes)
def divergences():
 audits=[];divs=[];width=[];starts=[];same={};native=[]
 for phase in ['smoke','div']:
  for p in folders(phase):
   for f in sorted((p/'cross').glob('*.json')):
    b=read(f);base=dict(key=b['key'],group=b['group'],source=b['source'],device=b['device'],generated=b['generated'],flush=b['ring0'][2],state=b['state'],prefix=b['prefix'],prefix_full_verified=bool(b['prefix_kv']))
    if phase=='smoke':
     for t in b['rows']:
      assert t.get('repeat_equal') or t.get('rollback_equal')
      audits.append(dict(**base,method=t['method'],k=t['k'],n=t['n'],valid_logits=t['valid_logits'],state_after=t['checkpoint'],forced=t.get('forced_accepted'),passed=True))
    else:
     native.append(b);d=b['divergence'];a,b2,*others=b['rows'];j=d['offset']
     assert a['output']==b2['output'] and a['logits']==b2['logits'] and a['output'][j]==d['token']
     row=dict(**base,div=d['div'],offset=j,k=a['k'],n=a['n'],token=d['token'],runner_up=a['top2'][j][1],margin=a['margin'][j],pos=a['positions'][j],repeat=True,bonus=int(j+1==a['n']),page=a['page_hash'],checkpoint=a['checkpoint'],valid_logits=a['valid_logits'],full_kv=b['prefix_kv'],cand=digest(a['cand']))
     matches=[]
     for t in others:
      k=min(a['k'],t['k'])+1
      assert t['cand'][:k]==a['cand'][:k]
      top=first(t['top'][:k],a['top'][:k])
      width.append(dict(**base,depth=a['k'],other=t['k'],shared=k,first_top_change=top,first_release_change=first(a['output'][:min(a['n'],t['n'])],t['output'][:min(a['n'],t['n'])]),top_change_at_div=int(t['top'][j]!=d['token'])if j<k else None,margin=t['margin'][j] if j<k else None))
      if j<k and t['top'][j]!=d['token']:matches.append(t['top'][j])
     same[b['key'],b['source']]=d['token']
     divs.append(dict(row,changes=matches))
 for r in divs:
  other='lean' if r['source']=='v3'else 'v3';r['matches_other']=same.get((r['key'],other)) in r['changes'];r['tag']='width reproduces switch' if r['matches_other'] else 'unresolved'
 assert len(divs)==32
 for (k,),pair in sorted(groupby(native,'key').items()):
  a,b=sorted(pair,key=lambda r:r['source']);common=a['prefix']==b['prefix']
  u,w=a['rows'][0],b['rows'][0];j=a['divergence']['offset'];h=b['divergence']['offset']
  assert u['positions'][j]==w['positions'][h] and a['generated']+j==b['generated']+h
  starts.append(dict(key=k,group=a['group'],same_start=common,same_k=u['k']==w['k'],consumed_equal=common and u['cand'][:j+1]==w['cand'][:h+1],full_kv_same=a['prefix_kv']==b['prefix_kv'] if common else None,state_same=a['state']==b['state'] if common else None,seed_same=a['seed_hash']==b['seed_hash'] if common else None,position_same=u['positions'][j]==w['positions'][h],margin_A=u['margin'][j],margin_C=w['margin'][h]))
 save('same_start',starts)
 save('P1_state',audits);save('P1_div',divs);save('P1_width',width)
if __name__=='__main__':
 for a in sys.argv[1:]:{'div':divergences,'high':p3,'gp':p4,'parser':parser}[a]()
