from verify384 import *
import gzip,datetime,collections
os.chdir(R)
outdir=R/'release'
outdir.mkdir(exist_ok=True)
def table(name,rows):
 with open(outdir/(name+'.csv'),'w')as f:
  t=csv.DictWriter(f,fieldnames=list(rows[0]));t.writeheader();t.writerows(rows)
def keep(o,names):return {k:o[k]for k in names.split()}
jobs=list(csv.DictReader(open('plan/jobs_384.csv',encoding='utf-8-sig')))
jm={x['job_id']:x for x in jobs};assert len(jm)==len(jobs)==384
rec=[];logs=[];scopes={};aux=[];cnt=0
with gzip.open(outdir/'rounds.csv.gz','wt',newline='')as rf,gzip.open(outdir/'packets.csv.gz','wt',newline='')as pf:
 rr=csv.writer(rf);pp=csv.writer(pf)
 rr.writerow('job_id round before after k verify_width accepted draft_graph_steps decisions actions bursts wall_ns forward_wall_ns sync_ns switch_ns changed_width graph'.split())
 pp.writerow('job_id packet tokens offset_s'.split())
 for i in [0,1]:
  last=-1
  for model in ('9B','4B'):
   w=R/model;mp={v:k for k,v in read(w/'methods.json').items()}
   plan,out,h,m=session(model,i,'formal')
   assert read(out/'mtp_check.json')==read(w/'out'/('qual'+str(i))/'mtp_check.json')
   formal_graph=read(out/'captures.json');qual_graph=read(w/'out'/('qual'+str(i))/'captures.json')
   # Qualification-only graphs: 4*15 switch checks, 5*15 rule checks and one tie check.
   assert qual_graph.pop('count')-formal_graph.pop('count')==136 and formal_graph==qual_graph
   assert read(out/'draft_kv.json')['dtype']=='torch.bfloat16'
   args=m['argv'];no_paths={'--host','--port','--model-path','--speculative-draft-model-path','--encoder-bootstrap-port'}
   opts={a:(args[j+1] if j+1<len(args)and not args[j+1].startswith('--') else True)for j,a in enumerate(args) if a.startswith('--') and a not in no_paths}
   assert int(opts['--context-length'])==40750 and int(opts['--speculative-num-steps'])==15
   scope=keep(m,'model sglang torch cuda triton gpu ring kmax seed methods protocol dispatch policy features code_sha256')
   scope.update(card=i,argv=opts,graph=read(out/'captures.json'),draft=read(out/'draft_kv.json'),mtp_sha=sha(out/'mtp_check.json'),parity=read(out/'action-parity.json'),controller=sha(w/'frozen.json'),p0=m['p0'],peak=read(out/'memory.json')['peak_mib'] if (out/'memory.json').exists()else None)
   scope['graphs']=read(out/'graphs.json');scope['path']=read(out/'target-path.json')
   scope['weight_dtype']=read(out/'physical.json')['shared_mtp_weights']
   scope['physical_buffers']=read(out/'physical.json')['buffers']
   scopes[model+str(i)]=scope
   assert len(list((out/'requests').glob('*.json')))==len(plan['jobs'])
   for key,method in plan['jobs']:
    job=plan['job_ids'][key+':'+method];j=jm[job]
    assert (j['key'],j['arm'],int(j['gpu']),j['model'])==(key,mp[method],i,model)
    x,rs=validate(w,out,key,method,job,h,i,'formal')
    assert x['start']>last and x['input_sha256']==j['input_sha256']
    last=x['end']
    for p,(n,t)in enumerate(x['packets']):pp.writerow([job,p,n,t-x['start']])
    for t,r in enumerate(rs):
     assert 'timeline' not in r and 'argmax' not in r
     rr.writerow([job,t,r['before'],r['after'],r['k'],r['verify_width'],r['accepted'],r['draft_graph_steps'],*[' '.join(map(str,r[label])) for label in ['decisions','actions','bursts']],r['wall_ns'],r['forward_wall_ns'],r['sync_ns'],r['switch_ns'],int(r['changed_width']),int(r['graph'])])
     cnt+=1
    rec.append(dict(**j,**keep(x,'output_sha256 output_tokens first_tokens seconds ttft decode_tokens decode_seconds rounds proposed accepted decisions verify_count non_emitting_rounds rounds_sha256 protocol'),ids_equal=1,fresh=1,stop=x['finish']['type'],raw_sha=sha(out/'requests'/(x['rid']+'.json')),total_wait_ns=sum(r['sync_ns']for r in rs),total_switch_ns=sum(r['switch_ns']for r in rs),last_packet=x['packets'][-1][1]-x['start'],clipped=sum(r['accepted']+1-(r['after']-r['before']) for r in rs)))
    logs.append(dict(job_id=job,card_sequence=j['card_sequence'],gpu=i,method=method,protocol=h,order_ok=1,utc_end=datetime.datetime.fromtimestamp((out/'requests'/(x['rid']+'.json')).stat().st_mtime,datetime.timezone.utc).isoformat(),graph_rounds=len(rs),a1_equal=1))
   print('PASS',model,i,len(plan['jobs']))
assert len(set(x['job_id']for x in rec))==len(rec)==384
for i in [0,1]:assert [int(x['card_sequence'])for x in rec if x['gpu']==str(i)]==list(range(1,193))
table('receipts_384',rec);table('execution',logs)
wr(outdir/'environment.json',scopes)
for p in Path('checks').glob('*'):
 if p.suffix in ('.json','.csv','.sha256'):__import__('shutil').copy(p,outdir/p.name)
for m in ('9B','4B'):
 for i in '01':
  for n in ['check384','numeric','eager-graph','switches']:
   p=Path(m)/'out'/('qual'+i)/(n+'.json');__import__('shutil').copy(p,outdir/(m+'_'+i+'_'+p.name))
for n in ['gpu.csv','timeline']:__import__('shutil').copy('ops/'+n,outdir/n)
wr(outdir/'coverage.json',dict(verified=len(rec),emitting=cnt,nonemitting=sum(r['non_emitting_rounds']for r in rec),clipping=sum(r['clipped']for r in rec)))
print('PASS',cnt,'rounds; 384 fresh')
