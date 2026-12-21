"""De-identified receipts. No inputs, token IDs, features, device identifiers or learned weights."""
from lib4 import *
from stats4 import calc,dump,BANDS,S
import gzip
P=D/'public'
def stage_units(stage):
 g={}
 for file in paths(stage):
  rec=read(file);assert sealed(stage,file.stem)
  op=D/stage/'ops'/rec['op']
  if op not in g:g[op]=verify_engine(op,'A' if stage in ['cost','naturalA'] else 'B')
  d=read(D/rec['doc']);trace(d,g[op]);match(d,rec['key'])
  assert rec['model']==read(D/'frozen/ready.json')['model']
  yield rec,op,d
def cost():
 pairs=[];repeat=[];tests=[]
 for unit,op,d in stage_units('cost'):
  key=unit['key'];meta=md()[key]
  for p in sorted(op.glob(f'{key}-*.cost')):
   z=read(p);assert z['key']==key and z['restored']
   fixed=z['fixed']
   for tag in S:
    base=dict(band=band(meta),key=key,fold=meta['fold'],anchor=z['anchor'],method=tag)
    v=z['variants'][tag];x=v['live'];y=v['preset']
    same=int(all(x[f]==y[f] for f in 'chain score_sha raw_hash k n state conv target_kv draft_kv next_seed'.split()))
    assert same and len(x['parts'])==x['k']-1
    times={}
    for step in ('live','preset','fixed'):
     a1=[(j,w) for j,w in enumerate(z['wall']) if w['method']==tag and w['step']==step]
     assert len(a1)==3
     times[step+'_ns']=int(st.median(w['wall_ns'] for j,w in a1))
     for j,w in a1:repeat.append(dict(**base,step=step,order=j,rep=w['rep'],k=w['k'],width=w['width'],N=w['n'],L=w['L'],wall_ns=w['wall_ns'],hash=w['raw_hash']))
    t=x['parts']
    pairs.append(dict(**base,**times,same=same,negative=int(x['negative']),k=x['k'],N=x['n'],N3=fixed['n'],decisions=len(x['actions']),
     actions=json.dumps(x['actions']),p_err=x['p_err'],read_us=sum(a2['read_ns'] for a2 in t)/1000,switch_us=x['switch_ns']/1000,
     **{k+'_us':sum(a2[k+'_ms'] for a2 in t)*1000 for k in ('feature','predict','cost','decision')}))
    tests.append(dict(**base,prefix_sha=z['prefix_sha'],restored=int(z['restored']),same=same,ref_l2=x['ref']['rel_l2'],preset_l2=y['ref']['rel_l2'],
         fixed_l2=fixed['ref']['rel_l2'],chain=x['chain'],emitted=x['raw_hash'],neg=int(x['negative']),scores=x['score_sha']))
 assert len(pairs)==984 and len(repeat)==8856
 dump(P/'cost_pairs.csv',pairs);dump(P/'cost_wall.csv',repeat);dump(P/'cost_audit.csv',tests)
def natural():
 records=[];actions=Counter();meta=md()
 with gzip.GzipFile(filename=str(P/'rounds.csv.gz'),mode='wb',mtime=0) as h:
  h.write(b'seq,turn,before,k,rows,L,N,raw_N,actions,reason\n')
  for card in ['A','B']:
   for u,op,d in stage_units('natural'+card):
    key=u['key'];m=u['method'];seq=u['seq'];x=meta[key]
    tr=d['trace']['rounds'];hist=Counter(r['k'] for r in tr)
    for i,r in enumerate(tr):
     a=r.get('actions',[])
     if a:
      for j,b,y in a:actions[card,band(x),m,j,b,y]+=1
      assert a[-1][2]==r['k']
      cause='cap' if r['k']==15 else 'best_m' if a[-1][1]==a[-1][0] else 'best_m+1'
     else:cause='native' if m=='Native3' else 'segmented'
     h.write(('%d,%d,%d,%d,%d,%d,%d,%d,%s,%s\n'%(seq,i,r['before'],r['k'],r['rows'],r['L'],r['N'],r['logical'],'|'.join('%d:%d:%d'%tuple(w) for w in a),cause)).encode())
    v=dict(seq=seq,card=card,band=band(x),key=key,fold=x['fold'],entropy=x['entropy'],rep=u['rep'],method=m,
     input_sha=d['input_sha'],output_sha=d['output_sha'],stop=d['finish']['type'],a1_match=1,rounds=len(tr),
     L=sum(r['L'] for r in tr),proposed=sum(i*j for i,j in hist.items()),decisions=sum(len(r.get('actions',[])) for r in tr),
     continued=sum(len(r.get('actions',[]))>1 for r in tr),crop=sum(r['logical']-r['N'] for r in tr),
     decode_tok_s=1e9*d['decode_n']/d['decode_ns'],e2e_tok_s=1e9*d['n']/d['total_ns'],peak=d['trace']['peak'],reserved=d['trace']['reserved'],
     **{t:d[t] for t in ['input_len','n','first_n','decode_n','ttft_ns','decode_ns','total_ns']},**{'k'+str(k):hist[k] for k in range(1,16)})
    records.append(v)
 dump(P/'requests.csv',sorted(records,key=lambda v:v['seq']))
 dump(P/'decisions.csv',[dict(card=c,band=b,method=t,m=m,best=k,action=y,n=n) for (c,b,t,m,k,y),n in sorted(actions.items())])
def integrity():
 cfg=read('manifest.json');evidence=[];t1=[];trials=[];tele=[]
 data=[json.loads(r) for r in Path('logs/monitor.jsonl').read_text().splitlines()]
 binding=[v for r in Path('logs/bindings.jsonl').read_text().splitlines() for v in json.loads(r)]
 for stage,count in [('collectA',31),('collectB',128),('cost',31),('naturalA',576),('naturalB',288)]:
  v=read(D/stage/'closed.json');card=v['role'];assert v['rc']==0
  assert count==len(paths(stage))
  e=verify_engine(D/stage/'ops'/v['name'],card,True)
  req=sum(read(x)['n'] for x in paths(stage))
  phys=cfg['cards'][card]
  bb=[u for u in binding if u['env']['P4_STAGE']==stage]
  assert bb and all(u['uuid']==phys and u['env']['P2_DRAFT']==str(D/'draft') and u['env']['CUDA_VISIBLE_DEVICES']==phys for u in bb)
  for f in sorted((D/stage/'ops').glob('trial_*.json')):
   h=read(f);trials.append(dict(stage=stage,attempt=len(trials)+1,start=int(h['start']),end=int(h['end']),role=h['role'],exit_code=h['rc'],sources=h['source']))
  obs=[]
  for t in data:
   if v['start']<=t['time']<=v['end']:
    line=next(z for z in t['gpus'].splitlines() if z.startswith(phys))
    other=[a for a in t['pids'].splitlines() if phys in a and int(a.split(',')[0]) not in {p['pid'] for p in bb}]
    y=list(map(float,line.split(',')[1:]))
    obs.append(dict(time=int(t['time']),stage=stage,card=card,temp=y[0],MHz=y[1],util=y[2],mem=y[3],power=y[4],unmatched=len(other)))
  tele.extend(obs)
  t1.append(dict(stage=stage,card=card,completed=count,expected=count,missing=0,exit_code=v['rc'],matched_pid=len(bb),
     R8_verified=1,weights=403,mappings=18,graphs=len(e),splits=16,token_n=req,seconds=v['end']-v['start'],max_temp=max(x['temp'] for x in obs),
     med_SM_MHz=st.median(x['MHz'] for x in obs),peak_used_MiB=max(x['mem'] for x in obs),max_unmatched=max(x['unmatched'] for x in obs)))
  src=read(D/stage/'sources.json')
  a=read(D/stage/'ops'/v['name']/'manifest.json')
  opts=a['argv'].copy()
  for key in ('--speculative-draft-model-path','--model-path','--host','--port'):
   opts[opts.index(key)+1]='$'+key[2:].upper().replace('-','_')
  evidence.append(dict(stage=stage,card=card,argv=opts,files=src,**{k:a[k] for k in 'gpu python sglang triton torch cuda route splits numeric'.split()}))
 a,b=[read(D/s/'closed.json') for s in ('collectA','collectB')]
 overlap=min(a['end'],b['end'])-max(a['start'],b['start'])
 assert overlap>0
 py={f.name:sha(f) for f in list(D.glob('*.py'))+list(D.glob('*.sh'))}
 put(P/'manifest.json',dict(engines=evidence,code=py,reference=read('reference.json')['base'],run=D.name,
     jobs_sha=sha('jobs.csv'),params_sha=sha('frozen/models.json'),collection_overlap_s=overlap,source_commit=cfg['source']['base'],
     start_times='UTC epoch',sampled_GPU_binding=True,R8=R8SHA,old=OLD,target_manifest_sha=sha(AZ/'fixed/weights.csv'),
     history=cfg['source']['files'],external_prompt_hash=sha(Y/'results/extra_inputs.csv'),a1=sha(AZ/'fixed/natural.csv'),cores='frozen',train_seed=446))
 dump(P/'T1.csv',t1);dump(P/'trials.csv',trials);dump(P/'telemetry.csv',tele)
 for f in ['jobs.csv','protocol.json','README.md']:shutil.copyfile(D/f,P/f)
def main():
 cost();natural();integrity()
 for name,tab in calc(P).items():dump(P/(name+'.csv'),tab)
 from threshold4 import explain
 explain(P)
 from decompose4 import diagnose
 diagnose(P)
 from chinese4 import write
 write(P)
if __name__=='__main__':main()
