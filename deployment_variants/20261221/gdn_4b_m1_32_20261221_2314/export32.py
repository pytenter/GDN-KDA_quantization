"""Run privately in the same working directory. Only the explicitly listed aggregate fields leave the host."""
from auto32 import *
import gzip,shutil,datetime,platform
def take(z,cols):return {k:z[k] for k in cols.split() if k in z}
def record(stage):
 d=Path('out')/stage
 a=rd(d/'manifest.json');proof=rd('plans/'+stage+'.sources')
 assert sha('plans/'+stage+'.sources')==a['protocol']
 out=take(a,'gpu model suite methods cap kmax sglang torch cuda triton natural_stop seed ring p0 protocol executions controller code_sha256')
 argv=a['argv'][:]
 for i,v in enumerate(argv):
  if v.startswith('/'):argv[i]='$MODEL'
  if argv[i-1] in ('--port','--host','--encoder-bootstrap-port'):argv[i]='[local]'
 assert argv[argv.index('--context-length')+1]=='40750' and '--disable-radix-cache'in argv
 out.update(argv=argv,sources=proof['hashes'],physical=rd(d/'physical.json'),peak_mib=rd(d/'memory.json')['peak_mib'],uuid_matches_previous=True,complete=rd(d/'complete.json'))
 if (d/'mtp_check.json').exists():
  for key in 'mtp_check draft_kv graphs captures action-parity target-path'.split():out[key]=rd(d/(key+'.json'))
  g=out['graphs']
  assert g['target_split_count']==g['draft_extend_split_count']==32 and g['real_and_graph_batch']==1 and not g['adaptive_controller']
  for n in ('numeric','eager-graph','switches'):
   if (d/(n+'.json')).exists():out[n]=rd(d/(n+'.json'))
 return out
def save(f,rows):
 with f.open('w',newline='') as out:
  w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main():
 formal='--qualification' not in sys.argv
 if formal:assert rd('COMPLETE.json')['matched']==192
 root=Path('release' if formal else 'precheck_release')
 root.mkdir(exist_ok=True)
 tags=['prear','presp']+(['ar32','test32'] if formal else [])
 receipts={};meta={};qual=[];checks=[];co=Counter()
 for i in (0,1):
  co+=v.validate0(i,'prear','presp')
  for tag in tags:
   receipts[tag,i]=audit(i,tag)
   meta[tag+str(i)]=record(tag+str(i))
  for (k,m),(x,rr) in receipts['presp',i].items():
   qual.append(dict(device=i,key=k,method=m,output=x['output_tokens'],input_sha256=x['input_sha256'],output_sha256=x['output_sha256'],a1_equal=True,rounds=len(rr),first=sum(r['accepted']==0 for r in rr),partial=sum(0<r['accepted']<r['k']for r in rr),full=sum(r['accepted']==r['k']for r in rr),flush=sum(r['ring_before'][2]for r in rr),wrap=sum(r['ring_before'][1]>r['ring_after'][1]for r in rr),decisions_checked=sum(len(r.get('checked_actions',[]))for r in rr),entropy_checked=sum(r.get('svip_checked',0)for r in rr),feature_max_delta=max((r.get('feature_max_delta',0)for r in rr),default=0)))
 assert all(rd('gate32.json')['counts'][k]==v for k,v in co.items())
 save(root/'qualification.csv',qual)
 for v0 in ('gate32','binding32','shard_check','fingerprint4'):
  dump(root/(v0+'.json'),rd(v0+'.json'))
 drv=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total,compute_cap,power.limit','--format=csv,noheader'],text=True)
 dump(root/'environment.json',dict(devices=drv.splitlines(),python=platform.python_version(),git=Path('commit.txt').read_text().strip(),model_revision=Path('ops/weight.ok').read_text().strip(),cpu_only_9B=True,controllers=sha('config.json'),stages=meta))
 if not formal:return
 rows=[];lastend=[0.,0.];hist={}
 with gzip.open(root/'rounds.csv.gz','wt',newline='')as out,gzip.open(root/'packets.csv.gz','wt',newline='')as pk:
  w=csv.writer(out);w.writerow('key method device repeat round k L N decisions extra_reads wall_ns sync_ns verify_width graph draft_graph_steps forward_wall_ns changed_width'.split())
  p=csv.writer(pk);p.writerow(['key','method','count','elapsed'])
  for job in jobs:
   k=job['key'];m=job['method'];i=int(job['gpu']);tag='ar32'if m=='ar'else'test32'
   row=receipts[tag,i][k,m];x,rr=row
   assert x['start']>=lastend[i]
   lastend[i]=x['end']
   ref=receipts['ar32',i][k,'ar'];v.compare(ref,row)
   d=Path('out')/(tag+str(i));raw=d/'requests'/(x['rid']+'.json')
   hist[':'.join((str(i),k,m))]=x['graph_histogram']
   assert x['graph_histogram'].get('DECODE/1/1',0)>0
   z=dict(job);z.update(take(x,'repeat input_tokens output_tokens output_sha256 first_tokens ttft seconds decode_tokens decode_seconds limit verify_count protocol'))
   z.update(device=i,stop=x['finish']['type'],raw_sha=sha(raw),round_sha=x.get('rounds_sha256',''),a1='equal' if m!='ar' else 'reference',ref_sha=sha(Path('out')/('ar32'+str(i))/'requests'/(ref[0]['rid']+'.json')),rounds=len(rr)if m!='ar'else'',proposed=x.get('proposed',''),accepted=x.get('accepted',''),non_emitting=x.get('non_emitting_rounds',''),decisions=x.get('decisions',''),reads=x.get('decisions',''),wall_ns=sum(y['wall_ns']for y in rr)if rr else '',sync_ns=sum(y['sync_ns']for y in rr)if rr else '')
   if m!='ar':
    checks.append(dict(device=i,key=k,method=m,length_equal=True,ids_equal=True,stop_equal=True,sha_equal=True,rounds=len(rr),graph_rounds=sum(y['graph'] for y in rr),widths='|'.join(str(a)for a in sorted(set(y['verify_width']for y in rr))),controller_steps=sum(len(y['decisions'])for y in rr),graph_draft_steps=x['graph_steps'],eager_fallback=0))
   for t in (256,512,1024,2048,4096):
    milestone=x['milestones'].get(str(t))
    z['n'+str(t)]=milestone[0] if milestone else ''
    z['t'+str(t)]=milestone[1]-x['start']if milestone else ''
    if milestone and rr:
     assert milestone[0]==next(y['after']for y in rr if y['after']>=t)
   for j,y in enumerate(rr,1):
    w.writerow([k,m,i,x['repeat'],j,y['k'],y['accepted'],y['after']-y['before'],len(y['decisions']),0,y['wall_ns'],y['sync_ns'],y['verify_width'],int(y['graph']),y['draft_graph_steps'],y['forward_wall_ns'],int(y['changed_width'])])
   for n,t in x['packets']:p.writerow([k,m,n,t-x['start']])
   rows.append(z)
 assert len(rows)==224 and len(checks)==192
 save(root/'requests.csv',rows);save(root/'equivalence.csv',checks)
 dump(root/'graph_histograms.json',hist)
 trials=[]
 for op in sorted(Path('ops').glob('*.log.json')):
  x=rd(op)
  trials.append(dict(tag=op.name.split('.')[0],start_utc=datetime.datetime.fromtimestamp(x['start'],datetime.timezone.utc).isoformat(),elapsed_s=x['elapsed'],status=x['status'],argv=' '.join(x['cmd'])))
 save(root/'attempts.csv',trials)
 dump(root/'complete.json',dict(**rd('COMPLETE.json'),executions=len(trials),errors=sum(q['status']!=0 for q in trials),divergences=len(list(Path('out').glob('*32?/*.divergence.json'))),active_devices=2))
 shutil.copyfile('ops/progress.jsonl',root/'progress.jsonl')
 print('Sanitized and compared',len(rows),len(checks))
if __name__=='__main__':main()
