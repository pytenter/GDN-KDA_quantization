"""Filter the historical P1 public receipts to exactly the declared 32 key/card pairs."""
import csv,json,gzip,hashlib,sys
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parents[1]
p1=Path(sys.argv[1])/'results/gdn_mtp_p1_20261218_1557'
dest=base/'data/9B';dest.mkdir(exist_ok=True,parents=True)
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
M={r['key']:r for r in rows(base/'plan/GDN_4B_32_manifest.csv')}
f=p1/'public/formal';sources=[f/'folds.json',p1/'tables/cases.csv',f/'kln.jsonl.gz']
F=json.loads(sources[0].read_bytes())
for k,r in M.items():
 assert F[k]['fold']==int(r['fold']) and F[k]['input_sha256']==r['input_sha256'] and F[k]['entropy']==r['entropy']
assert len(M)==32
methods=['ar','linear11','svip-tuned','v3','specpp','dv','svip-h16','svip-h24']+['fixed'+str(i)for i in range(1,16)]
# The 128 fully observed P1 keys are precisely the keys with native fixed15.
full={x['key']for x in rows(sources[1]) if x['method']=='fixed15'}
assert len(full)==128 and set(M)<=full
allrows=[x for x in rows(sources[1]) if x['key'] in full and x['method'] in methods]
assert len(allrows)==128*22*2
with open(dest/'full128.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=allrows[0].keys());w.writeheader();w.writerows(allrows)
(dest/'full128_folds.json').write_text(json.dumps({k:F[k]for k in sorted(full)},indent=2))
items={}
for x in rows(sources[1]):
 k,m=x['key'],x['method']
 if k not in M or x['device']!=M[k]['gpu'] or m not in methods: continue
 assert (k,m)not in items and x['input_sha256']==M[k]['input_sha256'] and x['input_tokens']==M[k]['input_tokens']
 items[k,m]=x
assert len(items)==704
for (k,m),x in items.items():
 ref=items[k,'ar']
 for fld in ('output_sha256','stop','output_tokens','first_tokens'):assert x[fld]==ref[fld]
 if m!='ar':assert x['a1']=='equal' and x['ref_sha']==ref['raw_sha']
with open(dest/'requests.csv','w',newline='')as out:
 w=csv.DictWriter(out,fieldnames=next(iter(items.values())).keys());w.writeheader();w.writerows(items.values())
seen=set()
with gzip.open(sources[-1],'rt') as g,gzip.open(dest/'rounds.csv.gz','wt',newline='')as out:
 w=csv.writer(out);w.writerow('key method device repeat round k L N decisions extra_reads wall_ns sync_ns'.split())
 for line in g:
  k,m,d,rep,rr=json.loads(line)
  if (k,m)not in items or d!=int(M[k]['gpu']):continue
  x=items[k,m]
  assert (k,m)not in seen and rep==int(x['repeat']) and len(rr)==int(x['rounds'])
  seen.add((k,m))
  if rr:
   s=list(map(sum,zip(*rr)))
   assert s[:4]==[int(x[t])for t in ['proposed','accepted','decode_tokens','decisions']]
   assert s[3]+s[4]==int(x['reads']) and s[5:]==[int(x['wall_ns']),int(x['sync_ns'])]
  w.writerows([k,m,d,rep,i]+a for i,a in enumerate(rr,1))
assert len(seen)==672
info=dict(commit=(base/'plan/commit.txt').read_text().strip(),files={str(z.relative_to(p1)):hashlib.sha256(z.read_bytes()).hexdigest() for z in sources},num_requests=len(items),num_matched=len(seen),repeats=Counter(x['repeat'] for x in items.values()),logical_device_only=True)
(dest/'source.json').write_text(json.dumps(info,indent=2))
print(info)
