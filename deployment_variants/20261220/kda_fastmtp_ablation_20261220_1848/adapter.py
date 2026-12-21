"""Private, single-backend bridge. Run after the 3-head quality and timing probes."""
import argparse,hashlib,json,os,subprocess,time,csv,sys
from pathlib import Path
from runner import read,put,rows,ids,h
from rank_native import table,get_models,reference
from run_blocks import sha,validate
ROOT=Path(__file__).resolve().parent
def loaded(op,q,wt):
 manifest=read(op/'manifest.json')
 assert manifest['gpu']=='NVIDIA GeForce RTX 4090' and manifest['sglang']=='0.5.19' and manifest['splits']==16
 assert manifest['numeric']=='aligned' and manifest['route']=='split16'
 u='GPU-'+manifest['uuid'].removeprefix('GPU-')
 assert u==os.environ['SPARE_UUID']
 argv=manifest['argv'];f=lambda name:argv[argv.index('--'+name)+1]
 assert f('tp-size')==f('max-running-requests')==f('speculative-eagle-topk')=='1'
 assert f('dtype')=='bfloat16' and f('mamba-ssm-dtype')=='float32' and f('speculative-algorithm')=='NEXTN'
 assert '--disable-radix-cache' in argv and f('random-seed')=='1'
 physical=Path(f('speculative-draft-model-path'))/'model-mtp.safetensors'
 assert physical.samefile(wt)
 side=read(op/'sidecar.json');loaded=read(op/'loaded.json')
 assert loaded['same_embed'] and loaded['same_head'] and loaded['dtype']=='torch.bfloat16'
 assert side['q']==q and len(side['raw'])==403 and not side['not_seen']
 assert len(side['translated'])==len(set(side['translated']))==18
 assert sorted(side['translated'])==sorted(read(Path(os.environ['FZ'])/'ops/speed-A-1-v2/sidecar.json')['translated'])
 assert side['raw']=={name:a[2] for name,a in read('results/tensor_hashes.json')[q].items()}
 state=read(op/'state.json');graphs=read(op/'graphs.json')
 assert state['buffers']['temporal']['dtype']=='torch.float32' and state['buffers']['temporal']['shape'][0]==18
 assert state['cache_len']==32 and state['fold_on_commit']
 assert len(graphs['states'])==15 and graphs['splits']==16
 assert all(v['dtype']=='torch.bfloat16' and v['split']==16 and v['causal'] for v in read(op/'draft-route.json')['captures'].values())
 return sha(physical.resolve()),u,graphs['states']
def audit(op,jobs,wt):
 q=jobs[0]['tag']; k=int(jobs[0]['k'])
 assert (op/'exit.rc').read_text().strip()=='0'
 sh,gpu,graphs=loaded(op,q,wt)
 inputs=read('private/inputs.json')
 data=[]
 for j in jobs:
  key=j['key']
  p=op/f'p2:{key}:{k}:speed.json'
  d=read(p);tr=d['trace']['rounds'];ar=read(Path('raw/AR')/(key+'.json'))
  assert d['ids']==ar['ids'] and d['finish']==ar['finish']
  assert d['input_sha']==ids(inputs[key]) and d['output_sha']==ids(d['ids'])
  assert d['n']==len(d['ids']) and d['first_n']==1 and d['decode_n']==d['n']-1
  assert d['decode_ns']+d['ttft_ns']==d['total_ns'] and d['cap']==4096
  pos=1
  for t in tr:
   assert t['before']==pos and t['N']==min(t['L']+1,d['n']-pos) and 0<=t['L']<=k
   assert t['fold']==1 and t['graph']==graphs[str(k)] and t['w']==t['ext_w']==t['rows']==k+1 and t['k']==k
   assert t['ext_split']==16 and t['ext_graph']=='p26-16-wall' and 'gpu' not in t
   pos+=t['N']
  assert pos==d['n']
  data.append(dict(tag=q,sha=sh,key=key,k=k,repeat=int(j['repeat']),gpu=gpu,
   decode_n=d['decode_n'],decode_ns=d['decode_ns'],n=d['n'],total_ns=d['total_ns'],input_sha=ids(inputs[key]),output_sha=ids(d['ids']),end=d['finish']['type'],
   ttft_ns=d['ttft_ns'],rounds=len(tr),accepted=sum(t['L'] for t in tr),proposal=k*len(tr),peak=d['trace']['peak'],raw_sha=sha(p)))
 validate(jobs,data,reference(Path('fixed/natural.csv')))
 return data
def main():
 ap=argparse.ArgumentParser()
 for x in ('jobs','weights','out'):ap.add_argument('--'+x,required=True,type=Path)
 a=ap.parse_args()
 assert ROOT==Path.cwd()
 jobs=rows(a.jobs);one=jobs[0];q=one['tag'];k=int(one['k'])
 assert len(jobs)==32 and {j['key'] for j in jobs}==set(reference(Path('fixed/natural.csv')))
 assert len({tuple(r[z] for z in ('tag','k','block','gpu','sha','repeat')) for r in jobs})==1
 assert one['gpu']==os.environ['CUDA_VISIBLE_DEVICES']==os.environ['SPARE_UUID']
 assert 1<=k<=5 and sha(a.weights)==one['sha']
 assert (Path('models')/q/'model-mtp.safetensors').samefile(a.weights)
 runid='speed%02d_%d'%(int(one['block']),time.time_ns())
 op=Path('ops')/runid
 dest=a.out.parent
 put(dest/'attempt.json',dict(id=runid,begin=time.time(),pid=os.getpid()))
 subprocess.run(['bash','stage.sh',q,runid,'B','fixed-speed'],env=dict(os.environ,AB_JOBS=str(a.jobs.resolve())),check=True)
 data=audit(op,jobs,a.weights)
 table(a.out,data)
 (dest/'engine').symlink_to(op.resolve(),target_is_directory=True)
 put(dest/'done.json',dict(id=runid,finished=time.time(),examples=len(data),sha=sha(a.out)))
if __name__=='__main__':main()
