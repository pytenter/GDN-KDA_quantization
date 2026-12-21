"""Run on the authorized host. Validate private receipts, emit aggregate-only diagnostics."""
import os,sys,hashlib,json,csv,math,random,statistics
from pathlib import Path
from collections import Counter, defaultdict
assert __debug__
base=Path(os.environ["BASE"])
nx=Path(os.environ["NX"])
tool=Path(os.environ["QC"])
phase=sys.argv[1]
assert phase in ("screen","confirm")
out=base.with_name(base.name+"_"+phase)
assert Path(os.environ["E4"])==out
sys.path.insert(0,str(out))
import lib4 as lib
read=lib.read
rows=lib.rows
sha=lib.sha
write=lib.table
export=base/"sanitized"/phase
export.mkdir(parents=True,exist_ok=True)
p=out/'public'
c=read(out/'protocol.json')
manifest=read(out/'manifest.json')
parent=read(nx/'manifest.json')
frozen=read(nx/'bundle/ready.json')
assert c['phase']==phase and manifest['protocol']==sha(out/'protocol.json')
assert c['source']==sha(tool/'SHA256SUMS') and c['panel']==sha(tool/'panel.csv')
assert c['parent_protocol']==sha(nx/'protocol.json')==parent['protocol']
assert c['model']==sha(nx/'bundle/models.json')==frozen['sha']
assert c['control']==sha(base/'control.json')==sha(out/'control.json')
assert manifest['cards']==parent['cards'] and len(set(manifest['cards'].values()))==2
assert all(sha(out/x)==h for x,h in manifest['runtime'].items())
assert sha(out/'jobs.csv')==manifest['jobs']
plan=rows(out/'jobs.csv')
variants=read(tool/'variants.json')
panel={r['key']:r for r in rows(tool/'panel.csv') if r['phase']==phase}
meta=lib.md()
assert len(panel)==8
assert all((meta[k]['fold'],meta[k]['entropy'],lib.band(meta[k]),meta[k]['ling_sha256'])==(t['fold'],t['entropy'],t['band'],t['input_sha']) for k,t in panel.items())
assert set(t['fold'] for t in panel.values())==set('0123')
for band in ('8K','32K'):
 for card in 'AB':
  assert sorted(t['entropy'] for t in panel.values() if t['band']==band and t['card']==card)==['high','low']
screen=phase=='screen'
n,cap,reps=(352,512,1) if screen else (48,1024,2)
if screen:
 assert plan==rows(tool/'jobs.csv') and set(c['methods'])==set(variants)
else:
 sp=base.with_name(base.name+'_screen')/'public'
 assert c['methods']==['Native3']+read(sp/'selection.json')['shortlist']
 assert set(panel).isdisjoint(x['key'] for x in rows(sp/'requests.csv'))
 for card in 'AB':
  seq=lambda rep:[(x['key'],x['method']) for x in plan if x['card']==card and x['rep']==rep]
  assert seq('1')==seq('2')[::-1]
assert len(plan)==n and len({(x['method'],x['key'],x['rep']) for x in plan})==n
assert {x['rep'] for x in plan}==set(map(str,range(1,reps+1)))
assert read(out/'ops/gpu_done.json')=={s:[n//2,n//2] for s in ('naturalA','naturalB')}
assert all(int(j['cap'])==cap and j['card']==panel[j['key']]['card'] and j['band']==panel[j['key']]['band'] and j['stage']=='natural'+j['card'] for j in plan)
ar={k:read(lib.FZ/'raw/AR'/(k+'.json')) for k in panel}
ar_sig=read(lib.FZ/'raw/AR/complete.json')['files']
assert all(ar_sig[k]==sha(lib.FZ/'raw/AR'/(k+'.json')) for k in panel)
control=read(base/'control.json')
assert control['unweighted_max_error']<1e-5 and control['arms']==variants
models=read(nx/'bundle/models.json')
raw=rows(p/'requests.csv')
assert len(raw)==n and len({r['seq'] for r in raw})==n
req={r['seq']:r for r in raw}
envs={};profiles=[]
for card in 'AB':
 stage='natural'+card
 w=out/stage
 assert read(w/'closed.json')['rc']==0 and len(lib.paths(stage))==n//2
 assert all(sha(w/'src'/f)==dig for f,dig in read(w/'sources.json').items())
 assert sha(w/'src/qs_policy.py')==sha(tool/'qs_policy.py')
 assert sha(w/'src/evaluate4.py')==sha(tool/'serve_eval.py')
 assert sha(w/'src/single.sh')==sha(nx/stage/'src/single.sh')
 for op in (w/'ops').glob('trial_*.json'):
  data=read(op)
  if data.get('rc')!=0:continue
  z=op.with_suffix('')
  assert data['source']==sha(w/'sources.json') and data['protocol']==manifest['protocol']
  assert data['role']==card and int((z/'exit.rc').read_text())==0
  g=lib.verify_engine(z,card,True)
  v=read(z/'manifest.json')
  assert v['mode']=='live' and v['block']=='B' and v['visible']==manifest['cards'][card]
  flags=v['argv'];cfg=json.loads(flags[flags.index('--cuda-graph-config')+1])
  assert cfg['decode']['bs']==[1] and cfg['decode']['backend']=='full'
  assert '--enable-linear-replayssm-spec' in flags and '--enable-deterministic-inference' in flags
  gate=read(z/'gate43.json');hot=read(z/'hot.json')
  assert gate['pinned'] and gate['units']==1785 and gate['graphs']==44 and gate['backends']==15
  assert hot['depths']==list(range(1,16)) and hot['package']==gate['package']==c['model']
  assert len({i for i in g.values()})==15 and len(read(z/'graphs.json')['grouped'])==90
  envs[card,z.name]=(g,z,hot['end'])
  profiles.append(dict(card=card,phase=phase,engine=v['sglang'],torch=v['torch'],cuda=v['cuda'],triton=v['triton'],graphs=len(g),decision_graphs=gate['graphs'],passed=1,elapsed_s=data['end']-data['start'],warm_start_s=hot['end']-data['start']))
assert len(envs)==2
class FeedbackCheck:
 def __init__(self,key,tag,pr,prices,epsilon):
  self.seed=random.Random(int(hashlib.sha256(f'446:{key}:{tag}'.encode()).hexdigest()[:16],16))
  self.t=[8.]*15;self.h=[v*8 for v in pr];self.c=prices;self.e=epsilon
 def check(self,r):
  q=1.;u=1.;values=[]
  for a,b,c in zip(self.h,self.t,self.c):
   q=min(q,a/b);u+=q;values.append(u-c)
  best=values.index(max(values))+1;explore=self.seed.random()<self.e
  assert r['greedy']==best and r['explore']==explore and r['k']==(15 if explore else best)
  for j in range(r['k']):
   w=20 if j>=best else 1
   self.t[j]+=w
   if j<r['L']:self.h[j]+=w

audit=[];total=Counter();cursor={};fast=defaultdict(Counter)
for j in plan:
 card=j['card'];stage=j['stage'];k=j['key'];m=j['method'];rep=int(j['rep']);unit=f'{k}-{m}-{rep}'
 assert lib.sealed(stage,unit)
 u=read(out/stage/'receipts'/(unit+'.json'))
 assert (u['key'],u['method'],u['rep'],u['seq'],u['package'])==(k,m,rep,int(j['seq']),c['model'])
 g,z,when=envs[card,u['op']]
 d=read(out/u['doc']);assert d['rid']==f'p2:{k}:{m}:r{rep}' and d['cap']==cap
 assert d['trace']==read(z/('trace-'+d['rid']+'.json'))
 lib.trace(d,g)
 assert d['input_sha']==ar[k]['input_sha']==panel[k]['input_sha']
 assert d['ids']==ar[k]['ids'][:cap] and d['n']==min(ar[k]['n'],cap)
 assert d['start_ns']+d['ttft_ns']==d['first_ns']==d['end_ns']-d['decode_ns']
 assert d['ts']>=when and d['start_ns']>=cursor.get(card,0)
 cursor[card]=d['end_ns']
 reason=d['finish']['type']
 assert reason in ('stop','length') and (d['n']==cap or d['finish']==ar[k]['finish'])
 if ar[k]['n']>cap:assert reason=='length'
 total['requests']+=1;total['A1_match']+=1;total[reason]+=1
 rr=d['trace']['rounds'];v=variants[m];b=j['band'];fold=panel[k]['fold']
 assert rr[0]['group']==m and rr[0]['package']==c['model']
 if m not in ('Native3','Segmented3'):
  assert rr[0]['bound']==[k,'C3',fold,b] and k in models[fold]['test'] and k not in models[fold]['train']
 if v['kind']=='online':
  feedback=FeedbackCheck(k,f'r{rep}',control['prior'][fold][b],models[fold]['prices'][b]['charge'],v['epsilon'])
 tally=Counter()
 for r in rr:
  kk,L=r['k'],r['L'];actions=r.get('actions',[])
  assert 1<=kk<=15 and r['target_launch']==kk+1 and r['draft']==r['extend']==r['fold']==1
  assert r['logical']==L+1 and r['N']>=1
  if m!='Native3':assert r.get('staged',1)==kk
  if m in ('Native3','Segmented3'):assert not actions and kk==3
  elif v['kind']=='online':
   assert not actions
   feedback.check(r)
  else:
   pos=v['m'] or 1
   assert actions
   for l,(seen,best,op,arg) in enumerate(actions,1):
    assert seen==pos and pos<=best<=15
    if op=='CHECK':
     assert l<len(actions) and arg in (1,2) and seen+arg<=14
     assert (m in ('D','D0')) or (v['kind']=='Strict' and arg==1 and best>seen)
     pos+=arg
    else:
     assert l==len(actions) and arg==kk
     if v['kind']=='probe':assert op=='FORCE' and kk==3
     else:assert op=='LOCK' and best==kk
     if v['kind']=='Strict':assert kk==seen or (seen,kk)==(14,15)
   if v['kind'] in ('S','probe'):assert len(actions)==1
  tally.update({'sum_k':kk,'rounds':1,'k'+str(kk):1,'k4plus':int(kk>=4),'hit4':int(L>=4),'reads':len(actions),'explore':int(r.get('explore',False)),'accept':L,'actual':r['N'],'crop':1+L-r['N'],'delivered4':int(L>=4 and r['N']>=4)})
  total['rounds']+=1
  for j0 in range(4,9):
   tally['selected_'+str(j0)]+=int(kk>=j0)
   tally['hit_'+str(j0)]+=int(L>=j0)
   tally['deliver_'+str(j0)]+=int(L>=j0 and r['N']>=j0)
 h=req[j['seq']];assert all(h[col]==val for col,val in j.items())
 assert all(int(h[col])==d[col] for col in ('n','decode_n','decode_ns','ttft_ns','total_ns'))
 assert all(int(h[col])==tally[col] for col in ('sum_k','rounds','k4plus','hit4','reads','explore',*['k'+str(i) for i in range(1,16)]))
 assert tally['actual']==d['decode_n'] and tally['rounds']==u['rounds']
 assert h['output_sha']==d['output_sha'] and h['input_sha']==d['input_sha']
 fast[m,b].update(tally);fast[m,b][reason]+=1
 if m in ('Probe2','Probe3'):
  sf=read(out/stage/'receipts'/(f'{k}-Segmented3-{rep}.json'))
  edge=lambda a:[(t['before'],t['k'],t['L'],t['N']) for t in a['trace']['rounds']]
  assert edge(d)==edge(read(out/sf['doc']))
  total['matched_probe_traces']+=1
 assert len(rr)==tally['rounds']
assert total['requests']==total['A1_match']==n
cols=('rounds','accept','actual','sum_k','reads','k4plus','hit4','delivered4','crop','explore','stop','length',*[a+str(j) for j in range(4,9) for a in ('selected_','hit_','deliver_')])
write(export/'counts.csv',[dict(method=m,band=b,**{col:a[col] for col in cols}) for (m,b),a in sorted(fast.items())])
def rate(x,k='decode'):
 return sum(int(z['decode_n' if k=='decode' else 'n']) for z in x)*1e9/sum(int(z[k+'_ns']) for z in x)
def geom(x):return math.prod(x)**(1/len(x))
allrows={(x['method'],x['band'],x['card']):x for x in rows(p/'rates.csv')}
board={x['method']:x for x in rows(p/'ranking.csv')}
ratios={}
for m in c['methods']:
 for k0 in ('decode','total'):
  pairs=[]
  for b in ('8K','32K'):
   for cc in ('A','B'):
    z=[q for q in raw if q['card']==cc and q['band']==b]
    a=[q for q in z if q['method']==m];n3=[q for q in z if q['method']=='Native3']
    assert len(a)==len(n3)==reps*2
    sample=lambda x:{(q['key'],q['rep'],q['input_sha'],q['output_sha'],q['n']) for q in x}
    assert sample(a)==sample(n3)
    t=rate(a,k0);r=rate(n3,k0)
    assert abs(float(allrows[m,b,cc]['decode_tps' if k0=='decode' else 'e2e_tps'])-t)<1e-9
    pairs.append(t/r)
  gain=(geom(pairs)-1)*100
  assert abs(gain-float(board[m]['overall_pct' if k0=='decode' else 'e2e_pct']))<1e-8
  if k0=='decode':ratios[m]=gain
eligible=sorted((q for q in ratios if q not in ('Native3','Segmented3','Probe2','Probe3')), key=lambda x:(-ratios[x],x))
assert eligible[:2]==read(p/'selection.json')['shortlist']
# Keep original timing tables and all prompts on this host. Only aggregate rows leave it.
import shutil
for name in ['summary.md','ranking.csv','rates.csv','selection.json']:
 shutil.copyfile(p/name,export/name)
write(export/'engine.csv',profiles)
total['length']+=0;total['stop']+=0
t0=min(read(q)['start'] for q in out.glob('natural?/ops/trial_*.json'))
t1=(p/'summary.md').stat().st_mtime
assert t1>t0
proof=dict(totals=dict(total),integrity='all',stage_s=t1-t0,protocol_sha=sha(out/'protocol.json'),jobs_sha=sha(out/'jobs.csv'),source_sha=sha(tool/'SHA256SUMS'),cpu_weight1_max_error=control['unweighted_max_error'],control_sha=sha(base/'control.json'),bundle_sha=c['model'],a1_sha_ok=True,comparison_cells=len(allrows),full_rank_audited=True)
lib.put(export/'audit.json',proof)
print('checked',phase,dict(total),round(t1-t0,2),eligible[:2])
