from pathlib import Path
import json,csv,sys
def pairs(m):
 root=Path('deploy')/m/'out'/('g14_'+m+'_b1')
 buckets={}
 for p in (root/'rounds').glob('early:*:0.json'):
  _,group,key,arm,rep=p.stem.split(':')
  if key.startswith('warm-'):continue
  if arm not in ('dl40','svip-tuned'):continue
  x=json.loads((root/'requests'/p.name).read_bytes())
  for z in json.loads(p.read_bytes()):
   b=buckets.setdefault((key,z['before']),{})
   assert arm not in b
   b[arm]=(z,x['input_sha256'],x['ids'][:z['before']])
 out=[]
 for (key,loc),row in sorted(buckets.items()):
  if len(row)!=2:continue
  l,a,b=row['dl40'];v,c,d=row['svip-tuned']
  assert a==c and b==d
  j=1+min(l['k'],v['k'])
  match=l['dl_chain'][:j]==v['dl_chain'][:j]
  out.append(dict(model=m,task=key.split('-')[0],start=loc,kS=l['k'],kV=v['k'],same_chain=int(match),nS=l['after']-loc,nV=v['after']-loc,Ls=l['accepted'],Lv=v['accepted']))
 print(m,len(out),sum(x['same_chain'] for x in out))
 with open('public/'+m+'_paired.csv','w') as f:
  writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
pairs(sys.argv[1])
