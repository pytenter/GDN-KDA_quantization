"""Second pass. Does not import the first verifier. Run on private server."""
import pathlib as pl,json,hashlib,sys,collections,struct,math,statistics
root=pl.Path(__file__).resolve().parents[2]/'gdn_mtp_component_selection_20261217_2025/main1'
load=lambda x:json.load(x.open())
def digest(t):
 return hashlib.sha256(struct.pack('<%sI'%len(t),*t)).hexdigest()
def cmp(a,b):
 i=next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]),None)
 return None if i is None else i+1
def verify(name):
 u=pl.Path(name);info=load(u/'p0.json')
 table=load(u/'rows.json')
 f=load(root/'folds.json')
 t={(r['key'],r['method']):r for r in table}
 truth={};diagnostics=[];raw=collections.defaultdict(list)
 kln={(k,m):v for k,m,v in map(json.loads,(u/'kln.jsonl').read_text().splitlines())}
 for path in sorted((u/'out').glob('*/requests/*.json')):
  v=load(path);key=v['key'];m=v['method'];assert (key,m)not in truth
  ids=truth[key,m]=v['ids'];x=t[key,m]
  assert x['output_sha256']==digest(ids) and hashlib.sha256(path.read_bytes()).hexdigest()==x['raw_sha']
  assert x['input_sha256']==f[key]['input_sha256']
  assert x['output_tokens']==len(ids) and x['decode_tokens']==len(ids)-v['first_tokens']
  assert x['seconds']==v['end']-v['start'] and x['decode_seconds']==v['end']-v['first_packet']
  seen=set();dup=0
  for j in range(len(ids)-3):
   gram=tuple(ids[j:j+4]);dup+=int(gram in seen);seen.add(gram)
  assert abs(dup/max(1,len(ids)-3)-x['dup4'])<1.e-12
  if m!='ar':
   vv=load(path.parents[1]/'rounds'/path.name)
   assert sum(a['after']-a['before'] for a in vv)==len(ids)-1
   assert [[a['k'],a['accepted'],a['after']-a['before']] for a in vv]==kln[key,m]
   assert sum(y['k']for y in vv)==v['proposed'] and sum(y['accepted'] for y in vv)==v['accepted']
  g=f[key]['group'];d=x['device'];rep=(f[key]['device']+d)%2
  old=load(root/'out'/f"{g}-{'ar' if m=='ar' else 'hi'}-{d}-{rep}"/'requests'/f'early:{g}:{key}:{m}:{rep}.json')
  assert cmp(ids,old['ids'])==x['old_cmp']['first'] and old['output_sha256']==digest(old['ids'])
  assert (ids==old['ids'] and old['finish']==v['finish'])==x['old_cmp']['exact']
  raw[g,m].append((v,ids,old))
 assert set(t)==set(truth)==set(kln)
 for (key,m),ids in truth.items():
  x=t[key,m];ref=truth[key,'ar']
  assert cmp(ids,ref)==x['vs_ar']['first']
  assert (ids==ref and x['finish']==t[key,'ar']['finish'])==x['vs_ar']['exact']
 for (g,m),vals in raw.items():
  toks=sum(len(ids)-v['first_tokens'] for v,ids,old in vals)
  sec=math.fsum(v['end']-v['first_packet'] for v,ids,old in vals)
  diagnostics.append(dict(group=g,method=m,num=len(vals),decoded=toks,seconds=sec,throughput=toks/sec,exact_ids=sum(ids==truth[v['key'],'ar'] for v,ids,_ in vals),eos=sum(v['finish']['type']=='stop' for v,_,_ in vals)))
 print(name,len(truth),'raw reconstruction OK')
 (u/'independent.json').write_text(json.dumps(diagnostics))
 return truth,t
if __name__=='__main__':
 left,right=[verify(n)for n in sys.argv[1:]]
 for records in [left,right]:
  assert len(records[0])==4*len({k[0]for k in records[0]})
 common=sorted(left[0].keys()&right[0].keys())
 cells=[]
 for k,m in common:
  a,b=left[0][k,m],right[0][k,m];v,x=left[1][k,m],right[1][k,m]
  assert v['device']!=x['device'] and v['rep']!=x['rep']
  cells.append(dict(key=k,method=m,first=cmp(a,b),same_ids=a==b,same_stop=v['finish']==x['finish']))
 if common:
  assert len(common)==256
  pl.Path('swapped.json').write_text(json.dumps(cells))
 print('cross-card',len(common),sum(t['same_ids']for t in cells))
