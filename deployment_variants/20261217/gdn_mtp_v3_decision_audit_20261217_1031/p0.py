"""Read only exposed P1/P3 data. No held-out prompts or corpus assembly."""
import sys,json,os,csv,hashlib,collections
from pathlib import Path
D=Path(__file__).resolve().parent;root=D.parents[2];Y=root/'results'/D.name;W=root/'run'/D.name
tag='gdn_mtp_v3_multiref_20261216_2140';P=root/'results'/tag;O=root/'run'/tag
sys.path.insert(0,str(root/'deployment_variants/20261216'/tag))
import panel_stats as s
s.save=lambda *args:None
rows=s.load('highref')
assert len(rows)==13266
ex=json.loads((O/'sources.json').read_bytes())
assert all(s.sha((O/'src'/k).read_bytes())==v for k,v in ex.items())
for r in (O/'freeze.sha256').read_text().splitlines():
 h,p=r.split();assert s.sha((O/p).read_bytes())==h
q=s.inputs('high');nat=s.natural(O/'out','hi',q);ar=s.natural(O/'out','ar',q)
assert len(nat)==1152 and len(ar)==64
def csvin(k):return list(csv.DictReader((P/(k+'.csv')).open()))
rr=csvin('P3_raw')
def ident(a):return tuple(str(a[k]) for k in 'key source plan rep m'.split())
idx={ident(a):a for a in rr}
assert len(idx)==len(rows)
for r in rows:
 v=idx[ident(r)]
 for f in ['n','k','prefix','state','out_sha','cand_sha','common']:assert str(r[f])==v[f]
 assert abs(r['t']-float(v['t']))<1e-10
stats={'P3':len(rows),'natural':len(nat),'ar':len(ar),'files':len(ex)}
pairs=collections.Counter()
for fp in (O/'out').glob('highref-*/cross/*.json'):
 u=s.read(fp);a=s.groupby(u['rows'],'method')
 for k,(x,y) in a.items():
  for f in 'k actions decisions output cand n ring'.split():assert x[f]==y[f]
  pairs['repeats']+=1
 for rep in range(2):
  items=[x for x in u['rows'] if x['repeat']==rep];big=max(items,key=lambda r:r['k'])
  for x in items:
   pairs['non_nested']+=x['cand']!=big['cand'][:x['k']+1]
stats['consistency']=dict(pairs)
raw=s.groupby(csvin('P1_raw'),'key','source','rep','plan')
aud=s.groupby(csvin('P2_checks'),'key','source','rep','plan')
for g in ['speed32','speed8']:
 r=[x for x in rows if x['group']==g and x['common'] and not x['rep']]
 blocks=s.groupby(r,'key','source','plan')
 act=collections.Counter()
 for v in blocks.values():
  assert len({(q['prefix'],q['state']) for q in v})==1
  d={x['m']:x['k'] for x in v};a,b=d['lean'],d['svip-tuned']
  for k,val in zip(['shorter','same','longer','one_more','one_to_two'],[a<b,a==b,a>b,a==b+1,b==1 and a==2]):act[k]+=int(val)
 out=stats[g]=dict(starts=len(blocks),action=dict(act));N=collections.Counter();T=collections.Counter()
 for key,v in aud.items():
  if v[0]['group']!=g:continue
  if not all(x['terminal']=='False' and all(x[k]=='True' for k in 'cand_across out_across common_L same_candidate same_out'.split())for x in v):continue
  d={x['m']:x for x in raw[key]}
  a,b=[int(d[m]['k'])for m in ['lean','svip-tuned']]
  for label,k in [('A',a),('S',b),('S+1',min(15,b+1))]:
   x=d['fixed'+str(k)];N[label]+=int(x['n']);T[label]+=float(x['t'])
 out['lookup']={k:N[k]/T[k] for k in N}
 z=s.groupby([x for x in nat if x['group']==g and x['m']in ['lean','svip-tuned']],'key')
 for flag in ['all','eos','capped']:
  req=[r for u in z.values() if flag=='all' or (flag=='capped')==any(i['finish']=='length' for i in u) for r in u]
  def speed(m):
   a=[r for r in req if r['m']==m];return sum(x['n'] for x in a)/sum(x['t']for x in a)
  a,b=speed('lean'),speed('svip-tuned')
  out[flag]=dict(n=len(req)//4,A=a,S=b,change=100*(a/b-1))
print(json.dumps(stats,indent=1));s.store(Y/'P0.json',stats)
