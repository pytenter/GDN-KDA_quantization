from initial import *
from collections import Counter,defaultdict
probe=sys.argv[1]
s=Q/probe/'out/probe'
plan=rd(Q/probe/'old.json')
assert rd(s/'complete.json')['passed'] and int((Q/probe/'probe.rc').read_text())==0
sums=Counter();checks=[];forks=[];by=defaultdict(dict)
for f in sorted((s/'requests').glob('*.json')):
 z=rd(f);u=rd(s/'rounds'/f.name);g,key,m=z['group'],z['key'],z['method']
 b,p=rec(g,key,m)
 full=z['ids']==b[:len(z['ids'])]
 assert digest(z['ids'])==z['output_sha256']
 assert z['input_sha256']==fold[key]['input_sha256']
 sums['matches_run_prefix']+=int(full);sums['requests']+=1
 info=plan[key+':'+m]
 for j,r in enumerate(u):
  l,n,t,k=r['before'],len(r['real_ids']),r['candidates'],r['k']
  shown=r['after']-l
  assert r['graph'] and r['verify_width']==k+1==len(t)
  assert z['ids'][l-1]==t[0] and z['ids'][l:r['after']]==r['real_ids'][:shown]
  assert t[1:n]==r['real_ids'][:-1] and (n==k+1 or t[n]!=r['real_ids'][-1])
  assert r['verify_positions']==list(range(z['input_tokens']+l-1,z['input_tokens']+l+k))
  assert n==r['accepted']+1
  wp,base,flush=r['cursor_in']
  step=n if flush else wp+n
  assert r['cursor_out']==[step,(base+wp)%32 if flush else base,int(step+2*(k+1)>32)]
  for i in range(n):
   top=r['logit_top2'][i];out=r['real_ids'][i]
   assert out==top[0][0] or (top[0][1]==top[1][1] and out<=min(top[0][0],top[1][0])),(key,m,l,i,top,out)
   sums['tied_positions']+=int(top[0][1]==top[1][1])
   sums['checked_positions']+=1
  sums['after_extend_alias_mismatch']+=int(r['argmax'][:n]!=r['real_ids'])
  sums['rounds']+=1;sums['flush']+=flush
  sums['reject_first' if n==1 else 'accept_all' if n==k+1 else 'partial']+=1
  if l<info['first']<=r['after']:
   i=info['first']-l-1
   top=r['logit_top2'][i]
   row=dict(key=key,m=m,first=info['first'],before=l,k=k,valid_row=i,verify_abs=r['verify_positions'][i],delivered=r['real_ids'][i],top2=top,margin=top[0][1]-top[1][1],role='draft' if i<n-1 else 'bonus' if n==k+1 else 'correction',matches=full)
   checks.append(row)
 for pos in info['positions']:
  x=rd(s/'cross'/f'{g}-{key}-{m}-{pos}.json');assert len(x['layers'])==112
  a=x['rows'][int(m=='svip-plus')]
  rr=next(t for t in u if t['before']==pos)
  assert a['cand']==rr['candidates'] and a['output']==rr['real_ids'] and a['logits']==rr['logits_sha256'] and a['ring']==rr['cursor_out']
  by[key,pos][m]=x
  for v in x['measurements']:
   label=v['label']
   sums['fork_'+label]+=1
   if label in ['rejected-tail','replay']:assert v['logit_max_abs']==0 and all(v['same'].values()) and v['first']==0,(key,pos,v)
   other=x['rows'][dict(policy=1,replay=2,**{'rejected-tail':3,'different-width':-1})[label]]
   main=x['rows'][0] if label=='policy' else a
   w1,w2=len(main['cand']),len(other['cand'])
   c=int(min(w1,w2)<4<=max(w1,w2))
   sums[label+'_cross']+=c
   sums[label+'_different']+=int(v['logit_max_abs']>0)
   sums[label+'_first_'+str(v['first'])]+=1
   forks.append(dict(key=key,m=m,committed=pos,kind=label,width1=w1,width2=w2,across=c,first=v['first'],max_abs=v['logit_max_abs'],top_equal=v['same_top'],valid_logits_equal=v['same']['valid_logits'],state_equal=v['same']['checkpoint'],kv_equal=v['same']['target_kv'],next_seed_equal=v['same']['next_seed'],ring_equal=v['same']['ring']))
for (key,pos),pair in by.items():
 if len(pair)<2:continue
 a=pair['lean11'];b=pair['svip-plus']
 assert a['prefix']==b['prefix']
 if pos==plan[key+':lean11']['positions'][0]:
  sums['pre_equal']+=int(a['state']==b['state'] and a['seed_hash']==b['seed_hash'])
  sums['diff_K']+=int(a['rows'][0]['k']!=b['rows'][1]['k'])
  sums['pre_width']+=1
  sums['post_equal']+=int(a['rows'][0]['checkpoint']==b['rows'][1]['checkpoint'])
assert len(checks)==len(plan)
save(probe+'_first',checks);save(probe+'_forks',forks)
(Q/(probe+'_totals.json')).write_text(json.dumps(sums,indent=2))
print(sums)
