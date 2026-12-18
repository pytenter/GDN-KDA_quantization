from pathlib import Path
import json,sys,hashlib,array
def load(p):return json.loads(p.read_bytes())
def summary(n):
 root=Path(n)/'out/x'
 x=[]
 for f in sorted((root/'cross').glob('*.json')):
  t=load(f);a=t['rows'][0];z=t['rows'];assert t['finished']
  for v in t['measurements']:
   # Original on-device measurements used a live list. Its -1 for suffix is local to that call.
   j=v['j']
   if j==-1:
    assert v['label']=='suffix'
    j,=[i for i,y in enumerate(z)if y['label']=='suffix']
   l,r=z[v['i']],z[j]
   first=v['first'];a=v['stats'].get(first,{});i=a.get('row',0)
   x.append(dict(run=n,key=t['key'],method=t['source'],generated=t['generated'],kind=v['label'],prefix=t['prefix'],w1=l['verify_width'],w2=r['verify_width'],absolute=t['position']+i,taps=l['tap_count'],first=first or ('logits' if v['logits']['ne'] else ''),**{key:a.get('first_row',{}).get(key,0)for key in ('ne','max','rel')},logits_ne=v['logits']['ne'],logits_max=v['logits']['max'],top_equal=v['top_equal'],aligned_state=v['same'].get('checkpoint'),aligned_target_kv=v['same'].get('target_kv')))
 rr=[]
 for f in sorted((root/'requests').glob('*.json')):
  r=load(f);z=load(root/'rounds'/f.name)
  assert hashlib.sha256(array.array('I',r['ids'])).hexdigest()==r['output_sha256']
  assert hashlib.sha256((root/'rounds'/f.name).read_bytes()).hexdigest()==r['rounds_sha256']
  last=None
  for a in z:
   l,h=a['before'],a['after'];w=a['verify_width'];count=len(a['real_ids']);wp,b,flush=a['cursor_in']
   if flush:last=l
   out=a['real_ids']
   assert a['argmax'][:count]==out and out[:h-l]==r['ids'][l:h] and a['candidates'][1:count]==out[:-1] and (count==w or a['argmax'][count-1]!=a['candidates'][count])
   pos=count if flush else count+wp
   assert a['cursor_out']==[pos,(b+wp)%32 if flush else b,int(pos+2*w>32)]
   assert a['verify_positions']==list(range(r['input_tokens']+l-1,r['input_tokens']+l+w-1))
   if l==1 or any(l<i<=h for i in [3,8,57]):
    rr.append(dict(run=n,key=r['key'],method=r['method'],before=l,w=w,anchor=a['verify_positions'][0],merge=last,ids=out,top2=a['logit_top2'][:count],argmax=a['argmax'][:count],ties=a['ties'][:count],candidates=a['candidates'],width_history=[v['verify_width']for v in z if v['before']<=l],after=h))
  print(n,r['key'],r['method'],r['output_tokens'],r['output_sha256'][:12],len(z))
 (Path(n)/'widths.json').write_text(json.dumps(x))
 (Path(n)/'chain.json').write_text(json.dumps(rr))
 for kind in ['repeat','suffix','boundary','sweep','early-merge']:
  q=[a for a in x if a['kind']==kind]
  print(n,kind,len(q),sum(bool(a['logits_ne'])for a in q),sum(not a['top_equal']for a in q),set(a['first'] for a in q))
for n in sys.argv[1:]:summary(n)
