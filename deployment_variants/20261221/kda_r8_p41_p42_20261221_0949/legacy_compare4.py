"""Local, read-only. Uses published GDN P1 results for the matched 32 prompts only."""
from stats4 import *
import gzip,hashlib
def rd(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def matched(base,dest):
 p=base/'results/gdn_mtp_p1_20261218_1557'
 k=base/'results/kda_mtp_p26_p27_20261219_1012'
 panel={r['key']:r for r in rd(k/'inputs.csv')}
 assert len(panel)==32
 methods=['fixed3','linear11']
 groups=defaultdict(list);indices=set()
 def band(key):return {'speed8':'8K','speed32':'32K'}[panel[key]['group']]
 for r in rd(p/'tables/cases.csv'):
  if r['key'] not in panel or r['method'] not in methods:continue
  assert r['input_sha256']==panel[r['key']]['qwen_sha256']
  groups[band(r['key']),r['method']].append(r)
  indices.add((r['key'],r['method'],int(r['repeat']),int(r['device'])))
 assert len(indices)==128
 file=p/'public/formal/kln.jsonl.gz'
 counts=defaultdict(Counter)
 with gzip.open(file,'rt') as f:
  for line in f:
   name,method,rep,card,data=json.loads(line)
   if name not in panel or method not in methods:continue
   indices.remove((name,method,int(rep),int(card)))
   counts[band(name),method].update(v[0] for v in data)
 assert len(indices)==0
 out=[]
 for (b,m),g in sorted(groups.items()):
  c=counts[b,m];n=sum(c.values())
  assert n==tot(g,'rounds') and sum(i*v for i,v in c.items())==tot(g,'proposed')
  out.append(dict(band=b,method=m,records=len(g),rounds=n,min_k=min(c),max_k=max(c),mean_k=tot(g,'proposed')/n,
     ge4_pct=100*sum(v for i,v in c.items() if i>=4)/n,decode_tok_s=tot(g,'decode_tokens')/sum(float(x['decode_seconds']) for x in g),
     **{f'k{i}':c[i] for i in range(1,16)}))
 dump(dest,out)
if __name__=='__main__':matched(Path(sys.argv[1]),Path(sys.argv[2]))
