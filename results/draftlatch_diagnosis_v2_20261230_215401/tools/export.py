"""Read-only independent re-audit of private measured requests. Run on the measured host."""
import csv,sys,gzip,json,time,collections,hashlib,subprocess,statistics,datetime
from pathlib import Path as P
def rd(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):
 with (out/(n+'.csv')).open('w',newline='')as h:
  w=csv.DictWriter(h,list(x[0]));w.writeheader();w.writerows(x)
def sig(z):return [z[k]for k in ('before','after','k','accepted','verify_width','actions','decisions')]
S=rd(P('seal.json'));out=P(sys.argv[1]);out.mkdir(exist_ok=False)
for n,h in S['files'].items():assert sha(P('src')/n)==h
arms={'ar':'AR','dl40':'A','extraB':'B','extraC':'C','extraD':'D','stepwise':'Step','svip-tuned':'SVIP'}
panel=list(csv.DictReader(open('src/panel.csv')))
units={x['unit']+('-t'+x['turn']if x['cap']=='1024'else ''):(i+1,x)for i,x in enumerate(panel)}
req=[];stage=[];tel=[];audit=[];prog=[];t0=10**20
for g,m in enumerate(['9B','4B']):
 for nm in ['coord','check']:
  for line in P(nm+str(g)+'.log').read_text().splitlines():
   if not line.startswith('20'):continue
   z=line.split();t=datetime.datetime.fromisoformat(z[0]).replace(tzinfo=datetime.timezone.utc).timestamp();t0=min(t,t0)
   prog.append(dict(model=m,stage=z[2],event=z[-1],s=t))
for x in prog:x['s']=round(x['s']-t0,3)
write('progress',prog)
with gzip.open(out/'time.jsonl.gz','wt',compresslevel=4)as ev,gzip.open(out/'rounds.csv.gz','wt',newline='',compresslevel=4)as fh,gzip.open(out/'packets.csv.gz','wt',newline='',compresslevel=4)as pk:
 wr=csv.writer(fh);wr.writerow('model id task arm rep index before after k accepted width decisions graph_steps wait_ns switch_ns forward_ns wall_ns'.split())
 stream=csv.writer(pk);stream.writerow('model id arm rep n offset_s'.split())
 for g,m in enumerate(['9B','4B']):
  w=P('deploy')/m
  assert sha(w/'engine.sha256')==S['code'][m][-1]
  subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
  assert sha(w/'src/online3.py')==S['code'][m][1]
  (out/('online3_'+m+'.diff')).write_bytes((w/'v2.diff').read_bytes())
  for row in csv.reader(open('logs/gpu'+str(g)+'.csv')):
   t,tag,pwr,sm,mem,util,temp,used,state,procs,load=map(str.strip,row)
   tel.append(dict(model=m,time_s=round(float(t)-t0,3),stage=tag,power_W=pwr,sm_MHz=sm,mem_MHz=mem,util_pct=util,temp_C=temp,used_MiB=used,pstate=state,compute_processes=procs))
  for tag,ref,mode,cap,num in S['stages'][m]:
   dest=w/'out'/tag
   if not (dest/'accepted.json').exists():
    assert '--partial' in sys.argv
    continue
   plan=w/'plans'/(tag+'.json');jobs=rd(plan)[tag];h=sha(plan)
   assert rd(dest/'accepted.json')['verified'] and rd(dest/'complete.json')['passed']
   assert rd(dest/'complete.json')['requests']==num==len(jobs['jobs'])==len(list((dest/'requests').glob('*.json')))
   manifest=rd(dest/'manifest.json')
   assert manifest['gpu_uuid']==S['devices'][g]
   assert manifest['code_sha256']==S['code'][m][1]
   n=0;ct=collections.Counter()
   for key,method,rep in jobs['jobs']:
    i,p=units[key];a=arms[method];d=p['dataset']
    assert int(cap)==int(p['cap'])
    band='speed32' if d=='32K' else 'speed8'
    fname=f'early:{band}:{key}:{method}:{rep}.json';j=rd(dest/'requests'/fname)
    assert j['protocol']==h and j['limit']==int(cap) and j['method']==method and j['repeat']==rep and j['key']==key
    meta=jobs['meta'][key+':'+method+':'+str(rep)]
    assert j['assignment']==meta and j['job_id']==meta['job_id'] and j['protocol_sha']==sha(P('seal.json'))
    ar=rd(w/'out'/ref/'requests'/f'early:{band}:{key}:ar:0.json')
    for c in ('input_sha256','history_sha256','ids','output_tokens','finish','limit','output_sha256'):
     assert j[c]==ar[c],(m,i,method,rep,c)
    out_n=j['output_tokens'];assert len(j['ids'])==out_n==j['packets'][-1][0]<=int(cap)
    assert j['first_tokens']==j['packets'][0][0]==1
    sec=j['end']-j['packets'][0][1];dec=out_n-1
    assert dec==j['decode_tokens'] and abs(sec-j['decode_seconds'])<1e-7 and abs(sec+j['ttft']-j['seconds'])<1e-7
    for u,t in j['packets']:stream.writerow([m,i,a,rep,u,round(t-j['start'],9)])
    if d=='MT' and p['turn']=='2':
     assert ar['history_sha256'] and ar['history_sha256']==rd(w/'out'/ref/'requests'/f'early:{band}:{p["unit"]}-t1:ar:0.json')['output_sha256']
    if mode=='ar':
     rows=rd(dest/'ar_trace'/fname) if not rep else []
     assert not rep and len(rows) in (dec,dec+1) or rep and not rows
     assert not any(hh.startswith('DECODE/') and not hh.endswith('/1') and cc for hh,cc in j['graph_histogram'].items())
    else:
     f=dest/'rounds'/fname
     assert sha(f)==j['rounds_sha256']
     rows=rd(f);assert j['rounds']==len(rows)==j['verify_count']-j['non_emitting_rounds']
     b=rd(dest/'rounds'/f'early:{band}:{key}:{"dl40" if a in "ABCD" else method}:0.json')
     assert [sig(z)for z in rows]==[sig(z)for z in b]
     if not rep:assert all(z['dl_chain']==y['dl_chain']and len(z['dl_chain'])==z['k']+1 for z,y in zip(rows,b))
     assert dec==sum(r['after']-r['before']for r in rows)
     for l,z in enumerate(rows):
      k=z['k'];assert z['graph'] and 1<=k<=15 and z['verify_width']==k+1 and z['draft_graph_steps']==k-1
      assert z['before']==(rows[l-1]['after'] if l else 1) and z['after']<=z['before']+k+1
      assert len(z['decisions'])+int(a in 'ABCD' and k==15)==len(z['actions'])
      if a in 'ABCD':assert z['actions']==[-1]*(k-2)+[k]
      if a in 'ABCD':assert len(z['decisions'])==min(13,k-1)
      if a=='SVIP':assert len(z['decisions'])==min(14,k)
      assert ('times'in z)==(rep==0)
      wr.writerow([m,i,d,a,rep,l,z['before'],z['after'],k,z['accepted'],z['verify_width'],len(z['decisions']),z['draft_graph_steps'],z['sync_ns'],z['switch_ns'],z['forward_wall_ns'],z['wall_ns']])
    if not rep:
     for l,z in enumerate(rows):
      assert z['graph']
      labels=[t[0]for t in z['times']]
      if mode=='ar':
       assert labels.count('ar_graph+')==1
      else:
       k=z['k']
       assert labels.count('target_verify_graph+')==labels.count('draft_extend_graph+')==1
       assert labels.count('extra_entropy+')==labels.count('extra_threshold+')==int(a in 'BD'and k<15)
       assert len(z['reads'])==len(z['decisions'])+int(a in 'CD'and k<15)
       if a in 'BD' and k<15:assert z['extra_checked'];ct['entropy_ok']+=1
       if a in 'ABCD':ct['matching_chain_rows']+=1
      keep=dict(model=m,id=i,task=d,arm=a,index=l,k=z.get('k',0),N=z['after']-z['before'] if mode!='ar' else int(l<dec))
      keep.update({k:z[k]for k in ['cal','times','proc','reads']if k in z})
      ev.write(json.dumps(keep,separators=(',',':'))+'\n')
    req.append(dict(model=m,gpu=g,id=i,task=d,turn=p['turn'],rep4way=p['rep4way'],arm=a,rep=rep,seq=meta['sequence'],stage=tag,limit=cap,prompt_n=j['input_tokens'],out_n=out_n,decode_n=dec,ttft_s=j['ttft'],decode_s=sec,total_s=j['seconds'],stop=j['finish']['type'],rounds=j.get('rounds',0),verifies=j['verify_count']or 0,proposed=j.get('proposed',0),accepted=j.get('accepted',0),calls=j.get('decisions',0),trace_n=len(rows)if not rep else 0,ar_equal=1))
    n+=1;ct['trace'if rep==0 else 'time']+=1
   stage.append(dict(model=m,stage=tag,requests=n,timed=ct['time'],probed=ct['trace'],entropy_ok=ct['entropy_ok'],matching_chain_rows=ct['matching_chain_rows'],uuid_match=1,protocol_match=1))
   print(m,tag,n,'PASS',flush=True)
write('requests',req);write('telemetry',tel);write('stages',stage)
assert len(req)==len({(x['model'],x['id'],x['arm'],x['rep'])for x in req})
(out/'attestation.json').write_text(json.dumps(dict(code={m:v[:2]for m,v in S['code'].items()},sources=S['files'],measured=sum(r['rep']>0 for r in req),total=len(req),complete=len(req)==504,extra_process_samples=sum(int(t['compute_processes'])>1 for t in tel)),indent=2))
