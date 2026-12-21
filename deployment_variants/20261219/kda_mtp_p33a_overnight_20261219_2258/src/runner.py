"""Isolated Ling P2 runner; actual SGLang engine, one active request, one GPU."""
import os,sys,json,csv,hashlib,array,time,subprocess,argparse,platform
from pathlib import Path
from collections import Counter,defaultdict
from time import perf_counter,perf_counter_ns
base=Path.cwd()
block=os.getenv('P2_BLOCK','A0');mode=os.getenv('P2_MODE','cpu')
dest=Path(os.environ.get('GDN_EVIDENCE','.'))
spec=block in ('B','N3','N3T')
ring=block=='B'
def h(b):return hashlib.sha256(b).hexdigest()
def ids(t):return h(array.array('I',t).tobytes())
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):return list(csv.DictReader(open(p)))
def put(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_name('.'+p.name+'-'+str(os.getpid()))
 with open(tmp,'w') as f:
  json.dump(x,f,allow_nan=False,ensure_ascii=False,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
target_runner=[]
def probe_state():
 import torch
 from sglang.srt.model_executor.model_runner import ModelRunner
 init=ModelRunner.init_cuda_graphs
 def wrap(r,*a,**kw):
  if not r.is_draft_worker:
   target_runner.append(r)
   pool=r.req_to_token_pool.mamba_pool;cache=pool.mamba_cache
   data={n:dict(shape=list(t.shape),dtype=str(t.dtype),bytes=t.numel()*t.element_size()) for n,t in vars(cache).items() if torch.is_tensor(t)}
   state=cache.temporal
   assert state.dtype==torch.float32 and state.shape[0]==18 and tuple(state.shape[2:])==(16,128,128)
   assert ring==bool(getattr(pool,'replayssm_is_kda',False)),list(data)
   if ring:
    assert cache.replayssm_rawv.shape[-2]==32 and getattr(cache,'intermediate_ssm',None) is None
    assert pool.replayssm_spec_fold
   put(dest/'state.json',dict(model=type(r.model).__name__,buffers=data,conv=[list(t.shape) for t in cache.conv],fold_on_commit=ring,cache_len=pool.linear_replayssm_cache_len))
   if not spec:
    import evidence
    evidence.loaded(r.model)
  return init(r,*a,**kw)
 ModelRunner.init_cuda_graphs=wrap
def install():
 import torch
 from sglang.srt.managers.scheduler import Scheduler
 torch.backends.cuda.matmul.allow_tf32=False
 probe_state()
 if os.getenv("P2_NUMERIC")=="aligned":
  import numeric
  numeric.install(block)
 if mode in ('arref','inspect'):
  import layers
  layers.install()
 if spec:
  import worker
  worker.install()
 else:
  native=Scheduler.run_batch
  stats=defaultdict(Counter)
  def call(s,b,*args,**kw):
   o=native(s,b,*args,**kw)
   if len(b.reqs)==1 and b.forward_mode.is_decode():
    d=stats[b.reqs[0].rid];d['rows']+=int(target_runner[-1].decode_cuda_graph_runner.raw_num_token);d['rounds']+=1;d['graph']+=int(o.can_run_cuda_graph)
    if mode=='arref' and d['rounds']<=64:
     torch.save(layers.get(1),dest/(b.reqs[0].rid+'-%d.pt'%d['rounds']))
   return o
  Scheduler.run_batch=call
  old=Scheduler.get_internal_state
  def flush(s,*a,**kw):
   r=old(s,*a,**kw)
   for rid,v in stats.items():put(dest/('trace-'+rid+'.json'),dict(v,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
   stats.clear()
   return r
  Scheduler.get_internal_state=flush
def flags(cfg,port):
 n=cfg['max_input']+4096+96
 draft=Path(os.environ['P2_DRAFT'])
 model=Path(os.environ['P2_TARGET'])
 graph=dict(decode=dict(backend='full',bs=[1],max_bs=1),prefill=dict(backend='disabled'))
 f=['--model-path',str(model),'--dtype','bfloat16','--tp-size','1','--device','cuda','--context-length',str(n),
    '--max-total-tokens',str(n+4608),'--mem-fraction-static','0.88','--sampling-backend','pytorch','--attention-backend','triton',
    '--linear-attn-backend','triton','--cuda-graph-config',json.dumps(graph),'--disable-overlap-schedule','--disable-radix-cache',
    '--mamba-radix-cache-strategy','no_buffer','--mamba-ssm-dtype','float32','--max-running-requests','1','--chunked-prefill-size','4096',
    '--max-prefill-tokens','4096','--stream-interval','1','--host','127.0.0.1','--port',str(port),'--random-seed','1','--decode-log-interval','10000000',
    '--trust-remote-code','--moe-runner-backend','triton','--enable-deterministic-inference','--json-model-override-args',
    json.dumps(dict(max_position_embeddings=262144,rope_scaling=dict(rope_type='yarn',factor=2.,original_max_position_embeddings=131072)))]
 if spec:
  k=15 if ring else 3
  f+=['--speculative-algorithm','NEXTN','--speculative-draft-model-path',str(draft),'--speculative-eagle-topk','1','--speculative-num-steps',str(k),'--speculative-num-draft-tokens',str(k+1),'--speculative-accept-threshold-single','1.0','--speculative-accept-threshold-acc','1.0']
 if ring:f+=['--enable-linear-replayssm-spec','--linear-replayssm-cache-len','32']
 return f
def request(engine,rid,inputs,cap):
 params=dict(temperature=0,top_k=1,top_p=1.,sampling_seed=1,max_new_tokens=cap,ignore_eos=False,no_stop_trim=True)
 first=None;start=perf_counter_ns()
 for packet in engine.generate(input_ids=inputs,rid=rid,sampling_params=params,stream=True):
  meta=packet['meta_info'];n=meta['completion_tokens']
  if first is None and n>0:first=perf_counter_ns();n0=n
 end=perf_counter_ns();out=packet['output_ids']
 assert first and meta['id']==rid and len(out)==n and meta['prompt_tokens']==len(inputs)
 assert not meta.get('cached_tokens',0) and not meta.get('num_retractions',0)
 reason=meta['finish_reason']['type'];assert reason in ('stop','length') and n<=cap and (reason!='length' or n==cap)
 engine.get_server_info()
 trace=read(dest/('trace-'+rid+'.json'))
 if spec:
  assert len(trace['rounds'])==int(meta['spec_verify_ct']), (len(trace['rounds']),meta['spec_verify_ct'])
 else:assert trace['graph']==trace['rows']==trace['rounds']==n-1,trace
 return dict(rid=rid,ids=out,input_sha=ids(inputs),input_len=len(inputs),output_sha=ids(out),n=n,first_n=n0,ttft_ns=first-start,total_ns=end-start,decode_ns=end-first,decode_n=n-n0,finish=meta['finish_reason'],cap=cap,trace=trace,ts=time.time())
def main():
 import torch,sglang,triton
 from sglang.srt.server_args import ServerArgs
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
 gpu=torch.cuda.get_device_properties(0)
 assert gpu.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(gpu.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES']
 assets=read('results/assets.json');inputs=read('private/inputs.json')
 meta=rows('results/inputs.csv');assert len(meta)==len(inputs)==32
 for r in meta:assert ids(inputs[r['key']])==r['ling_sha256']
 if mode=='collect':
  inputs=read('private/extra.json');meta=rows('results/extra_inputs.csv')
  assert len(meta)==len(inputs)==128 and all(ids(inputs[r['key']])==r['ling_sha256'] and r['role']=='train' for r in meta)
 meta=[r for r in meta if r['group']=='speed32']
 inputs={r['key']:inputs[r['key']] for r in meta}
 assert len(inputs)==16
 opts=flags(assets,39871)
 p=argparse.ArgumentParser();ServerArgs.add_cli_args(p);cfg=ServerArgs.from_cli_args(p.parse_args(opts))
 manifest=dict(route=os.getenv('P26_ROUTE'),splits=int(os.getenv('P26_SPLITS',0)),numeric=os.getenv("P2_NUMERIC"),argv=opts,torch=torch.__version__,sglang=sglang.__version__,triton=triton.__version__,cuda=torch.version.cuda,python=platform.python_version(),gpu=gpu.name,uuid=str(gpu.uuid),mode=mode,block=block,loaded=sglang.__file__,start=time.time())
 prev=read('private/parent/manifest.json')
 for k in ['gpu','uuid','argv','torch','triton','sglang','cuda','python','loaded','numeric','route','splits','block']:
  assert prev[k]==manifest[k],k
 assert manifest['sglang']=='0.5.19' and mode in ('opt','closed')
 put(dest/'manifest.json',manifest);print('P2 engine',block,mode,flush=True)
 engine=sglang.Engine(server_args=cfg)
 try:
  engine.get_server_info()
  cases={};longest=max(inputs,key=lambda x:len(inputs[x]))
  for r in meta:cases.setdefault((r['group'],r.get('entropy','train')),r['key'])
  order=list(dict.fromkeys([longest]+list(cases.values())))
  def run(key,k,tag,cap):
   rid=f'p2:{key}:{k}:{tag}';print('BEGIN',rid,cap,flush=True)
   result=request(engine,rid,inputs[key],cap);put(dest/(rid+'.json'),result)
   print('END',rid,result['n'],result['finish'],result['output_sha'][:12],flush=True);return result
  if mode=='p2smoke':
   for key in order:run(key,15 if ring else 3 if spec else 0,'short',64)
  else:
   import execution
   execution.go(run,inputs,meta,order,sys.argv[4:])
 finally:engine.shutdown()
if __name__=='__mp_main__':install()
elif __name__=='__main__':main()
