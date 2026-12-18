"""Read only inputs. Fail closed on a wrong UUID, wrong frozen job, graph fallback, duplicate key or changed output."""
import json,array,sys,hashlib,collections,csv,os,statistics
from pathlib import Path
def read(f):return json.loads(f.read_bytes())
def dump(f,x):f.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(array.array('I',x)).hexdigest()
def dup(ids):
 if len(ids)<4:return 0.
 return 1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/(len(ids)-3)
def first(a,b):
 return next((i for i,(x,y) in enumerate(zip(a,b),1)if x!=y),None)
def cmp(a,b):
 i=first(a['ids'],b['ids'])
 return dict(exact=i is None and a['ids']==b['ids'] and a['finish']==b['finish'],first=i,
             status='token' if i else 'length' if len(a['ids'])!=len(b['ids']) else 'end' if a['finish']!=b['finish'] else 'equal',
             left=a['ids'][i-1] if i else None,right=b['ids'][i-1] if i else None)
H=Path(__file__).resolve().parents[2]/'gdn_mtp_component_selection_20261217_2025/main1'
def extract(d,partial=False):
 cfg=read(d/'p0.json');device=cfg['device'];stage=cfg['stage'];ph=sha(d/'frozen.sha256')
 fold=read(H/'folds.json');tasks=read(d/'tasks.json');caps=read(d/'old.json')
 for name in ['input-tokens.json','config.json','selected.pt','folds.json','fit.json','new-test.json','src/live.py','src/actions.py','src/dispatch3.py','src/predict3.py','src/paired_deep.py','src/draft_grouped.py']:
  assert sha(H/name)==sha(d/name),name
 result={};records=[];stats=[]
 for name,task in tasks.items():
  p=d/'out'/name
  if partial and not (p/'manifest.json').exists():continue
  m=read(p/'manifest.json')
  if not partial:assert read(p/'complete.json')==dict(suite=m['suite'],requests=len(task['jobs']),passed=True)
  assert m['protocol']==ph and m['seed']==1 and m['natural_stop'] and m['ring']==32 and m['kmax']==15
  assert m['controller']==sha(d/'config.json') and m['code_sha256']==sha(d/'src/online3.py')
  assert m['executions']==[[k,how,task['rep']]for k,how in task['jobs']]
  if not partial or (p/'physical.json').exists():
   physical=read(p/'physical.json')
   assert physical['buffers']['temporal']['dtype']=='torch.float32' and physical['state_kv_dtype']=='torch.bfloat16' and physical['ring_length']==32
  if m['suite']!='ar' and (not partial or (p/'complete.json').exists()):
   g=read(p/'graphs.json')
   assert g['target_widths']==g['draft_extend_widths']==list(range(2,17)) and g['target_split_count']==g['draft_extend_split_count']==32
  for k,how in task['jobs']:
   rep=task['rep'];group=fold[k]['group'];u=fold[k]['device']^device
   file=f'early:{group}:{k}:{how}:{rep}.json'
   fn=p/'requests'/file
   if partial and not fn.exists():continue
   t=read(fn);limit=caps[k+':'+how]['cap'];ids=t['ids']
   assert limit==t['limit'] and 0<len(ids)==t['output_tokens']<=limit and digest(ids)==t['output_sha256']
   assert t['method']==how and t['key']==k and t['protocol']==ph and t['repeat']==rep and t['input_sha256']==fold[k]['input_sha256']
   assert t['input_tokens']==fold[k]['length'] and len(ids)-t['first_tokens']==t['decode_tokens']
   assert t['decode_seconds']==t['end']-t['first_packet'] and t['seconds']==t['end']-t['start']
   assert not any(x in (248044,248046) for x in ids[:-1])
   assert (t['finish']['type']=='stop' and ids[-1] in (248044,248046)) or (t['finish']['type']=='length' and len(ids)==limit)
   assert (k,how) not in result
   base=H/'out'/f"{group}-{'ar' if how=='ar' else 'hi'}-{device}-{u}"
   bm=read(base/'manifest.json');ref=read(base/'requests'/f'early:{group}:{k}:{how}:{u}.json')
   for field in ('gpu_uuid','model','controller','seed','sglang','ring','torch','cuda','triton'):assert bm[field]==m[field],field
   assert ref['protocol']==bm['protocol']==sha(H/'frozen.sha256') and digest(ref['ids'])==ref['output_sha256'] and ref['input_sha256']==t['input_sha256']
   r=[];tail=0
   if how!='ar':
    f=p/'rounds'/file;assert sha(f)==t['rounds_sha256']
    rows=read(f);prev=1
    for j,v in enumerate(rows):
     k1=v['k'];l=v['accepted'];n=v['after']-v['before']
     assert v['graph'] and v['verify_width']==k1+1 and 1<=k1<=15 and v['before']==prev
     assert k1==3 if how=='fixed3' else 2<=k1<=15
     assert 1<=n<=l+1<=k1+1
     if n!=l+1:assert j==len(rows)-1;tail=l+1-n
     prev=v['after'];r.append((k1,l,n))
    assert prev==len(ids)
   else:
    assert t['graph_histogram'].get('DECODE/1/1',0)>0 and not t['graph_histogram'].get('DECODE/1/0',0)
   item={k0:t[k0]for k0 in ('key','method','input_sha256','output_sha256','output_tokens','input_tokens','first_tokens','ttft','seconds','decode_seconds','decode_tokens','verify_count','finish')}
   item.update(device=device,gpu=m['gpu_uuid'],rep=rep,fold=fold[k]['fold'],stage=stage,band=group,protocol=ph,task=name,
             dup4=dup(ids),rounds=len(r),clip=tail,cap=limit,unemitted=t.get('non_emitting_rounds'),raw_sha=sha(fn),round_sha=t.get('rounds_sha256'),
             original_sha=ref['output_sha256'],old_n=len(ref['ids']),old_time=ref['decode_seconds'],old_decode=ref['decode_tokens'],old_end=ref['finish'],old_cmp=cmp(t,ref))
   records.append(item);stats.append([k,how,r]);result[k,how]=t
 for item in records:
  k=item['key']
  if (k,'ar') in result:item['vs_ar']=cmp(result[k,item['method']],result[k,'ar'])
 print(d,stage,len(records),collections.Counter((x['method'],x.get('vs_ar',{}).get('status'))for x in records))
 if not partial:
  assert len(records)==sum(len(t['jobs'])for t in tasks.values())
  dump(d/'rows.json',records)
  with (d/'kln.jsonl').open('w') as f:
   for row in stats:print(json.dumps(row,separators=(',',':')),file=f)
 return records,result
if __name__=='__main__':
 for name in sys.argv[1:]:extract(Path(name),'PARTIAL' in os.environ)
