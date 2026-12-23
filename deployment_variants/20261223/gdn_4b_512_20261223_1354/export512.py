"""Run only on private host. Keep A1 tokens, device IDs, logits, raw logs, classifier and features there."""
from audit512 import *
import datetime,gzip,platform
root=Path('release')
def take(x,keys):return {k:x[k] for k in keys.split() if k in x}
def save(n,rs):
 with (root/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def env(d):
 q=rd(d/'manifest.json')
 a=take(q,'model gpu suite methods cap kmax sglang torch cuda triton natural_stop seed ring p0 protocol executions controller code_sha256')
 args=q['argv'][:]
 for i,s in enumerate(args):
  if s.startswith('/'):args[i]='$MODEL'
  if args[i-1] in ('--port','--host','--encoder-bootstrap-port'):args[i]='[local]'
 a.update(argv=args,sources=rd('plans/'+d.name+'.sources')['hashes'],uuid_matches_original=True)
 for p in ('physical','mtp_check','graphs','predictor512','draft_kv','captures','action-parity','target-path','numeric','eager-graph','switches','complete'):
  if (d/(p+'.json')).is_file():a[p]=rd(d/(p+'.json'))
 a['peak_mib']=rd(d/'memory.json')['peak_mib']
 return a
def export():
 assert rd('COMPLETE.json')['formal']==512
 root.mkdir(exist_ok=True)
 histrows=rows(last/'delivery/data/4B/requests.csv')
 raw={};profile={};qual=[];drift=[];verify=[];ch={};clocks={}
 for i in (0,1):
  ref=oldcases('ar32',i)
  old=oldcases('test32',i)
  for (k,m),r in old.items():v.compare(ref[k,'ar'],r)
  for h in histrows:
   if int(h['gpu'])!=i:continue
   key=h['key'];m=h['method'];a=ref[key,m][0]if m=='ar'else old[key,m][0]
   assert sha(last/'out'/(('ar32' if m=='ar' else 'test32')+str(i))/'requests'/(a['rid']+'.json'))==h['raw_sha']
  lastend=0.
  for stage in ('qual','pre','formal','post'):
   d=Path('out')/(stage+str(i))
   c=audit(i,stage);profile[d.name]=env(d)
   if stage=='qual':
    for (k,m),(x,r)in c.items():
     qual.append(dict(gpu=i,key=k,method=m,input_sha256=x['input_sha256'],output_sha256=x['output_sha256'],n=x['output_tokens'],a1=True,rounds=len(r),decisions=sum(len(y['decisions'])for y in r),first=sum(y['accepted']==0 for y in r),partial=sum(0<y['accepted']<y['k']for y in r),full=sum(y['accepted']==y['k']for y in r),widths='|'.join(map(str,sorted(set(y['verify_width']for y in r)))),entropy_checks=sum(y.get('svip_checked',0) for y in r),cpu_gpu=True))
    continue
   for j in queue(i,stage):
    k=j['key'];m=j['method'];u=j['job_id'];x,rr=c[k,m]
    assert x['start']>=lastend and u not in raw
    lastend=x['end']
    base=ref[k,'ar'][0]
    meta=dict(j)
    meta.update(take(x,'repeat input_tokens output_tokens output_sha256 first_tokens ttft seconds decode_tokens decode_seconds limit verify_count protocol'))
    meta.update(device=i,stop=x['finish']['type'],raw_sha=sha(d/'requests'/(x['rid']+'.json')),round_sha=x['rounds_sha256'],a1='equal',ref_sha=sha(last/'out'/('ar32'+str(i))/'requests'/(base['rid']+'.json')),rounds=len(rr),proposed=x['proposed'],accepted=x['accepted'],non_emitting=x['non_emitting_rounds'],decisions=x['decisions'],reads=x['decisions']+sum(y.get('feedback_read',0)for y in rr),wall_ns=sum(y['wall_ns']for y in rr),sync_ns=sum(y['sync_ns']for y in rr),switch_ns=sum(y['switch_ns']for y in rr))
    for t in (256,512,1024,2048,4096):
     mile=x['milestones'].get(str(t))
     meta['n'+str(t)]=mile[0] if mile else ''
     meta['t'+str(t)]=mile[1]-x['start']if mile else ''
     if mile: assert mile[0]==next(y['after']for y in rr if y['after']>=t)
    assert x['graph_histogram'].get('DECODE/1/1',0)>0
    raw[u]=meta,rr,x['packets'],x['start']
    if stage=='formal':
     verify.append(dict(device=i,key=k,method=m,length_equal=True,ids_equal=True,stop_equal=True,sha_equal=True,rounds=len(rr),graph_rounds=sum(y['graph'] for y in rr),widths='|'.join(str(a)for a in sorted(set(y['verify_width']for y in rr))),controller_steps=sum(len(y['decisions'])for y in rr),graph_draft_steps=x['graph_steps'],eager_fallback=0))
    else:
     prev,r=old[k,m]
     drift.append(dict(job_id=u,stage=stage,gpu=i,context=j['context'],entropy=j['entropy'],key=k,method=m,same_trajectory=pattern(rr)==pattern(r),output_equal=x['ids']==prev['ids'],input_same=x['input_sha256']==prev['input_sha256'],old_decode=prev['decode_seconds'],new_decode=x['decode_seconds'],old_e2e=prev['seconds'],new_e2e=x['seconds'],old_ttft=prev['ttft'],new_ttft=x['ttft'],decode_rate_ratio=prev['decode_seconds']/x['decode_seconds'],e2e_rate_ratio=prev['seconds']/x['seconds'],old_rounds=len(r),new_rounds=len(rr)))
 assert len(raw)==536 and len(drift)==24 and len(verify)==512
 for label,sch in [('new',jobs),('controls',controls)]:
  save('requests_'+label+'.csv',[raw[j['job_id']][0]for j in sch])
  with gzip.open(root/('rounds_'+label+'.csv.gz'),'wt',newline='') as out,gzip.open(root/('packets_'+label+'.csv.gz'),'wt',newline='') as pk:
   w=csv.writer(out);w.writerow('key method device repeat round k L N decisions extra_reads wall_ns sync_ns verify_width graph draft_graph_steps forward_wall_ns changed_width'.split())
   p=csv.writer(pk);p.writerow(['key','method','count','elapsed'])
   for job in sch:
    z,r,pack,t0=raw[job['job_id']];k=z['key'];m=z['method']
    for j,y in enumerate(r,1):
     w.writerow([k,m,z['gpu'],0,j,y['k'],y['accepted'],y['after']-y['before'],len(y['decisions']),y.get('feedback_read',0),y['wall_ns'],y['sync_ns'],y['verify_width'],int(y['graph']),y['draft_graph_steps'],y['forward_wall_ns'],int(y['changed_width'])])
    for n,t in pack:p.writerow([k,m,n,t-t0])
 save('equivalence_new.csv',verify);save('drift.csv',drift);save('qualification.csv',qual)
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total,compute_cap,power.limit','--format=csv,noheader'],text=True)
 dump(root/'environment.json',dict(devices=gpu.splitlines(),python=platform.python_version(),git='b660e474bee9fb9979ae50f25601a589472af04d',model_revision=Path('ops/weight.ok').read_text(),stages=profile))
 trials=[]
 for op in sorted(Path('ops').glob('*.log.json')):
  x=rd(op)
  trials.append(dict(tag=op.name.split('.')[0],start_utc=datetime.datetime.fromtimestamp(x['start'],datetime.timezone.utc).isoformat(),elapsed_s=x['elapsed'],status=x['status'],argv=' '.join(x['cmd'])))
 save('attempts.csv',trials)
 for p in ['DRIFT.md','gate512.json','binding512.json','shard_check.json','fingerprint4.json','binding32.json','qualification_rounds.csv','train_check.json','fit/trained/summary.json','ops/train.times','ops/status.jsonl','COMPLETE.json']:
  shutil.copyfile(p,root/Path(p).name)
 print('PRIVATE_A1_PASS',len(verify),len(drift),len(histrows))
if __name__=='__main__':export()
