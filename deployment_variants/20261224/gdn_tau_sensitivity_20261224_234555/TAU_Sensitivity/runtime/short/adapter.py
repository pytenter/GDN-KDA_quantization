"""Dual-card runner. Only dispatch incomplete engines. Never retry an output mismatch."""
import sys,os,fcntl,subprocess,time,argparse,gzip,shutil,traceback
from audit import *
def event(kind,i,**more):
 with (R/'ops'/('worker'+str(i)+'.jsonl')).open('a')as f:f.write(json.dumps(dict(t=time.time(),event=kind,gpu=i,**more))+'\n')
def envcheck():
 q=check_files()
 assert (R/'ops/qual.rc').read_text().strip()=='0'
 assert rd(R/'checks/qualification.json')
 assert all(filehash(R/k)==v for k,v in rd(R/'checks/runner.json').items())
 assert rd(R/'queue.json')['physical']==640
 assert len(rows(R/'jobs.csv'))==640
 return q
def validate_part(m,i,st,check=True):
 tag='run'+st+str(i);w=R/'deploy'/m;out=w/'out'/tag
 if not out.exists():return []
 if any(out.glob('*.divergence.json')):raise RuntimeError('divergence '+str(out))
 if not (out/'manifest.json').exists():return []
 plan=rd(w/'plans'/(tag+'.json'))[tag]
 cfg=out,plan,(w/'plans'/(tag+'.sha')).read_text().strip()
 tok=rd(w/'input-tokens.json');batch=[]
 if check:engine(m,i,tag)
 gap=False
 for key,arm,_ in plan['jobs']:
  if not (out/'requests'/reqname(key,arm)).exists():
   assert not check
   gap=True
   continue
  assert not gap
  batch.append(validate_file(m,i,tag,key,arm,cfg,tok)[0])
 return batch
def worker(i):
 envcheck()
 lock=(R/'ops'/f'worker{i}.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 total=[]
 files=rows(R/'jobs.csv')
 refs=[x for x in files if int(x['gpu'])==i]
 dst=R/f'gpu{i}.csv'
 for m in MODELS:
  for st in ['AR','SD']:
   tag='run'+st+str(i);out=R/'deploy'/m/'out'/tag
   if not (out/'complete.json').exists():
    prev=validate_part(m,i,st,False)
    event('launch',i,model=m,tag=tag,resume=len(prev))
    if shutil.disk_usage(R).free<400*1024**2:raise RuntimeError('low disk')
    logfile=R/'ops'/f'{m}-{tag}-{time.time_ns()}.log'
    with logfile.open('wb') as f:
     rc=subprocess.call(['bash','code/engine.sh','run',m,str(i),st],cwd=R,stdout=f,stderr=subprocess.STDOUT)
    event('exit',i,rc=rc,model=m,tag=tag)
    if rc:
     if list(out.glob('*.divergence.json')):raise RuntimeError('AR divergence, inspect preserved receipt')
     tail=logfile.read_bytes()[-16384:]
     print('failed',tag,rc,logfile.name,flush=True)
     if rc in [72,137,143,-9,-15] or any(k in tail for k in [b'Connection reset',b'CUDA out of memory',b'Broken pipe',b'Timed out',b'Killed',b'BrokenPipeError']):sys.exit(75)
     raise RuntimeError('unexpected failure')
   part=validate_part(m,i,st)
   total.extend(part)
   assert all(all(r[k]==v for k,v in j.items())for r,j in zip(total,refs[:len(total)],strict=True))
   write(R/'checks'/f'validated{i}.csv',csvbytes(total))
   event('checked',i,n=len(total),model=m,tag=tag)
 assert len(total)==320
 write(dst,csvbytes(total))
def validate_inputs(m,i):
 # Independent reconstruction at audit. No reference answers or tests available to engine.
 from transformers import AutoTokenizer
 w=R/'deploy'/m;out=w/'out'/('runAR'+str(i));args=rd(out/'manifest.json')['argv']
 tok=AutoTokenizer.from_pretrained(args[args.index('--model-path')+1],local_files_only=True)
 bank={r['unit']:r['user_messages'] for r in map(json.loads,(R/'private/messages.jsonl').read_text().splitlines())}
 plan=rd(w/'plans'/('runAR'+str(i)+'.json'))['runAR'+str(i)]
 entries=rd(w/'input-tokens.json');bound={}
 for key,arm,_ in plan['jobs']:
  j=plan['meta'][key+':ar:0'];u=j['unit'];x=bank[u];seq=[{'role':'user','content':x[0]}]
  if j['turn']=='2':
   r=rd(out/'requests'/reqname(u+'-t1','ar'))
   ans=tok.decode(r['ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
   seq.extend([{'role':'assistant','content':ans},{'role':'user','content':x[1]}])
  text=tok.apply_chat_template(seq,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  ids=tok.encode(text,add_special_tokens=False)
  if j['turn']=='2':bound[key]=dict(input_ids=ids,input_sha256=ih(ids),history_sha256=ih(r['ids']))
  else:assert entries[key]['input_ids']==ids
 assert len(bound)==4
 return bound
def audit():
 pr=envcheck();jobs=rows(R/'jobs.csv');data=[];run=R.name;sig=filehash(R/'protocol.json')
 pub=R/'public';pub.mkdir(exist_ok=True)
 env=[];counter=collections.Counter()
 with gzip.open(pub/'rounds.csv.gz','wt',newline='')as stream,gzip.open(pub/'packets.csv.gz','wt',newline='')as packets:
  wr=csv.writer(stream);pw=csv.writer(packets)
  wr.writerow('job_id round before after k accepted width decisions actions graph draft_steps feedback_read one_more wall_ns forward_ns wait_ns switch_ns'.split())
  pw.writerow(['job_id','packet','n','offset'])
  for i in [0,1]:
   batch=[]
   for m in MODELS:
    extra=validate_inputs(m,i)
    tok=rd(R/'deploy'/m/'input-tokens.json')
    for st in ['AR','SD']:
     tag='run'+st+str(i)
     cfg=engine(m,i,tag)
     a=rd(cfg[0]/'manifest.json')
     env.append(dict(tag=tag,**{k:a[k] for k in ['model','gpu','sglang','torch','cuda','triton','code_sha256','ring','cap','controller','natural_stop','seed','methods','p0']}))
     assert len(list((cfg[0]/'requests').glob('*.json')))==len(cfg[1]['jobs'])
     for k,arm,_ in cfg[1]['jobs']:
      d,rs,pts,x=validate_file(m,i,tag,k,arm,cfg,tok,extra)
      batch.append(d)
      for j,r in enumerate(rs,1):
       wr.writerow([d['job_id'],j,r['before'],r['after'],r['k'],r['accepted'],r['verify_width'],' '.join(map(str,r['decisions'])),' '.join(map(str,r['actions'])),int(r['graph']),r['draft_graph_steps'],r.get('feedback_read',0),int(r.get('p12_extend',False)),r['wall_ns'],r['forward_wall_ns'],r['sync_ns'],r['switch_ns']])
      for j,(n,t) in enumerate(pts,1):pw.writerow([d['job_id'],j,n,t-x['start']])
      counter.update(requests=1,rounds=len(rs),packets=len(pts),output_tokens=x['output_tokens'],A1=int(arm=='ar'),second_turn=int(d['turn']=='2'))
   assert csvbytes(batch)==(R/f'gpu{i}.csv').read_bytes()
   data+=batch
 assert len(data)==len(set(x['raw_sha']for x in data))==640 and counter['A1']==64 and counter['second_turn']==sum(j['turn']=='2' for j in jobs)==160
 assert all(all(r[k]==v for k,v in j.items())for r,j in zip(data,jobs,strict=True))
 assert all(x['ids_equal']==1 for x in data)
 write(pub/'environment.json',env)
 write(R/'audit_raw.json',dict(run_id=run,protocol=sig,physical=len(data),sha256={f'gpu{i}.csv':filehash(R/f'gpu{i}.csv')for i in range(2)},a1_ok=True,identity_ok=True,timing_ok=True,policy_ok=True,coverage_ok=True,graph_ok=True,counts=dict(counter)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--repo');p.add_argument('--run');p.add_argument('--gpu',type=int)
 a=p.parse_args();assert Path(a.run).resolve()==R and Path(a.repo).exists() and sys.flags.optimize==0
 if a.stage=='preflight':envcheck()
 elif a.stage=='worker':worker(a.gpu)
 elif a.stage=='audit':audit()
 elif a.stage=='report':subprocess.run([sys.executable,'-B',str(R/'code/report.py'),str(R)],check=True,cwd=R)
 else:raise ValueError(a.stage)
