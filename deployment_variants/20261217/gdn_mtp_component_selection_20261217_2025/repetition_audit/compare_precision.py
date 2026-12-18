"""A matched diagnostic, never appended to formal performance receipts."""
from initial import *
from collections import Counter,defaultdict
import re
probe=sys.argv[1]
d=Q/probe
s=d/'out/probe'
assert rd(s/'complete.json')['passed'] and int((d/'probe.rc').read_text())==0
caps=set((int(a),int(b)) for a,b in re.findall(r'REDUCTION_OFF_VERIFY (\d+) (\d+)',(d/'probe.log').read_text(errors='replace')))
assert {(l,w)for l in (0,31)for w in range(2,16)}<=caps,caps
plan=rd(d/'old.json')
by=defaultdict(dict);audit=Counter();out=[];forks=[]
for f in sorted((s/'requests').glob('*.json')):
 z=rd(f);u=rd(s/'rounds'/f.name);g,key,m=z['group'],z['key'],z['method']
 b,p=rec(g,key,m)
 assert digest(z['ids'])==z['output_sha256'] and z['input_sha256']==fold[key]['input_sha256']
 assert len(z['ids'])==plan[key+':'+m]['cap'] or z['ids'][-1] in (248044,248046)
 by[key][m]=(z['ids'],b,u)
 assert b[0]==z['ids'][0]
 for j,r in enumerate(u):
  l,n,t,k=r['before'],len(r['real_ids']),r['candidates'],r['k']
  assert {(l,k+1)for l in (0,31)}<=caps,(key,m,k)
  assert r['graph'] and r['verify_width']==k+1==len(t)
  assert z['ids'][l-1]==t[0] and z['ids'][l:r['after']]==r['real_ids'][:r['after']-l]
  assert t[1:n]==r['real_ids'][:-1] and (n==k+1 or t[n]!=r['real_ids'][-1])
  assert r['verify_positions']==list(range(z['input_tokens']+l-1,z['input_tokens']+l+k))
  assert n==r['accepted']+1 and r['verify_argmax'][:n]==r['real_ids']
  wp,base,flush=r['cursor_in']
  step=n if flush else wp+n
  assert r['cursor_out']==[step,(base+wp)%32 if flush else base,int(step+2*(k+1)>32)]
  audit['checked']+=n;audit['rounds']+=1;audit['flush']+=flush
 for pos in plan[key+':'+m]['positions']:
  x=rd(s/'cross'/f'{g}-{key}-{m}-{pos}.json')
  a=x['rows'][int(m=='svip-plus')]
  rr=next(t for t in u if t['before']==pos)
  assert a['cand']==rr['candidates'] and a['output']==rr['real_ids'] and a['logits']==rr['logits_sha256'] and a['ring']==rr['cursor_out']
  if (Q/'rep1/out/probe/cross'/f'{g}-{key}-{m}-{pos}.json').exists():
   orig=rd(Q/'rep1/out/probe/cross'/f'{g}-{key}-{m}-{pos}.json')
   if pos==1:
    assert orig['prefix']==x['prefix'] and orig['seed_hash']==x['seed_hash']
    audit['paired_initial']+=1
  for v in x['measurements']:
   label=v['label'];audit[label]+=1
   if label in ['rejected-tail','replay']:assert v['logit_max_abs']==0 and all(v['same'].values()) and v['first']==0
   other=x['rows'][dict(policy=1,replay=2,**{'rejected-tail':3,'different-width':-1})[label]]
   main=x['rows'][0] if label=='policy' else a
   w1,w2=len(main['cand']),len(other['cand'])
   assert {(l,w)for l in (0,31)for w in (w1,w2)}<=caps
   forks.append(dict(key=key,m=m,committed=pos,kind=label,width1=w1,width2=w2,across=int(min(w1,w2)<4<=max(w1,w2)),first=v['first'],max_abs=v['logit_max_abs'],top_equal=v['same_top'],valid_logits_equal=v['same']['valid_logits'],state_equal=v['same']['checkpoint'],kv_equal=v['same']['target_kv'],next_seed_equal=v['same']['next_seed'],ring_equal=v['same']['ring']))
assert 2*len(by)==len(plan)
for key,paths in sorted(by.items()):
 (a,oa,xa),(b,ob,xb)=[paths[m]for m in ('lean11','svip-plus')]
 i=first(oa,ob);p=min(len(a),len(b))
 assert i==plan[key+':lean11']['first']
 now=first(a[:p],b[:p])
 out.append(dict(key=key,compared=p,original_first=i,reduced_off_first=now or '',common_through_original=int(not now or now>i),same_through_end=int(not now),same_including_stop=int(a==b),new_a=len(a),new_b=len(b),a_at_i=a[i-1] if i<=p else '',b_at_i=b[i-1] if i<=p else '',a_changed=first(a[:p],oa[:p]),b_changed=first(b[:p],ob[:p]),old_lean11_dup4=dup(oa[:p]),old_svip_dup4=dup(ob[:p]),new_lean11_dup4=dup(a[:p]),new_svip_dup4=dup(b[:p])))
save(probe+'_contrast',out);save(probe+'_forks',forks)
(d/'contrast.json').write_text(json.dumps(audit,indent=2))
print(audit)
print(Counter((r['kind'],r['across'],r['first'])for r in forks))
