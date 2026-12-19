"""Immutable protocol and private completion markers. CPU only."""
import csv,json,hashlib,itertools,sys,os,array
from pathlib import Path
from runner import h,read,rows,ids,put
from execution import verify
def signature():
 files=[Path(p) for p in ['frozen/panel.csv','frozen/protocol.json','results/models.json','results/training.json','results/inputs.csv','results/assets.json','private/weights.sha']]
 files+=sorted(p for p in Path('src').iterdir() if p.suffix in ('.py','.sh') and p.stem not in ('report','audit','export','controller_stats','monitor'))
 return h(json.dumps([(str(p),h(p.read_bytes())) for p in files]).encode())
def location(j):return Path('raw')/('r'+j['rep']+'-'+j['key']+'-'+j['method']+'.json')
def valid(j,s):
 p=location(j)
 if not p.is_file() or not p.with_suffix('.sha').is_file():return False
 assert h(p.read_bytes())==read(p.with_suffix('.sha'))['sha']
 a=read(p);assert a['signature']==s and a['job']==j and a['cap']==4096
 assert a['total_ns']==a['ttft_ns']+a['decode_ns'] and a['decode_ns']>0
 assert 156895 not in a['ids'][:-1] and (a['ids'][-1]==156895 or a['n']==4096)
 assert a['decode_n']==a['n']-a['first_n'] and a['input_sha']==j['input_sha']
 verify(a,j['key'],j['method'])
 return True
def schedule():
 meta=rows('results/inputs.csv');g={}
 for r in meta:g.setdefault((r['fold'],r['group'],r['entropy']),[]).append(r)
 assert len(g)==16 and all(len(q)==2 for q in g.values())
 keys=[g[k][i] for i in (0,1) for k in sorted(g,key=lambda k: (int(k[0])+int(k[1]=='speed8')+2*int(k[2]=='high'))%4)]
 order=[]
 for half in (0,1):
  batch=keys[half*16:(half+1)*16];ar=[];spec=[]
  for j,r in enumerate(batch):
   a='BCDEF';n=(j+half)%5
   spec.extend((r,x) for x in a[n:]+a[:n]);ar.append((r,'A'))
  order+=ar+spec if half==0 else spec+ar
 jobs=[]
 for rep,items in enumerate([order,order[::-1]],1):
  for r,m in items:
   jobs.append(dict(seq=len(jobs),rep=rep,key=r['key'],fold=r['fold'],band='8K' if r['group']=='speed8' else '32K',entropy=r['entropy'],method=m,block='A1' if m=='A' else 'B',input_sha=r['ling_sha256']))
 assert len(set((j['key'],j['rep'],j['method']) for j in jobs))==384
 with open('frozen/panel.csv','x',newline='') as f:
  w=csv.DictWriter(f,list(jobs[0]));w.writeheader();w.writerows(jobs)
 put('frozen/protocol.json',dict(reference='f6394fc5e48925beb56652b5fc8f57fba166ac9f',model='Ling-3.0-tiny',engine='SGLang 0.5.19',gpu='RTX 4090',tp=1,batch=1,graph=True,weights='bf16',kv='bf16',state='fp32',target='aligned KDA 16 split',spec='NEXTN full history, ReplaySSM 32 slots fold on accepted prefix, extend 16 split',AR='P2 A1 aligned single position, native FP32 state',seed=1,temperature=0,top_k=1,eos=156895,max_new=4096,methods=read('results/methods.json'),F1b='OOF KDA P2.7 max p prefix, GDN logit 446',C5='per-length training OLS over k=1..15, seconds times training max fixed throughput; no additional fee',stops='GDN actions 11/01 with feasible argmax and early lock',order='balanced halves A/spec then spec/A, per-key spec rotation, reverse all in rep2',boot='10000 prompt-stratified entropy within length; keep both repeats',exposed=32))
def seal(tag):
 root=Path('ops')/tag
 assert (root/'exit.rc').read_text().strip()=='0' and read(root/'pass.json')['ok']
 audit=[read(p) for p in root.glob('audit-*.json')]
 assert len(audit)>=6 and all(x['ok'] for x in audit) and sum('negative' in x for x in audit)==2
 assert all(h(Path(p).read_bytes())==sha for sha,p in [s.split() for s in (root/'source.sha').read_text().splitlines()])
 assert read(root/'controller.json')['observers']==14
 put('frozen/gate.json',dict(signature=signature(),tag=tag,checks=len(audit),source=h((root/'source.sha').read_bytes())))
if __name__=='__main__':
 if sys.argv[1]=='plan':schedule()
 elif sys.argv[1]=='seal':seal(sys.argv[2])
 elif sys.argv[1]=='remaining':
  stamp=signature();assert stamp==read('frozen/gate.json')['signature']
  jobs=rows('frozen/panel.csv')
  for _,grp in itertools.groupby(jobs,lambda x:x['block']):
   active=[int(j['seq']) for j in grp if not valid(j,stamp)]
   if active:print(jobs[active[0]]['block'],min(active),max(active)+1)
