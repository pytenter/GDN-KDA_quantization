"""A shadow decision at the real draft/verify boundary. Never changes acceptance."""
import torch as t, numpy as np,json
from time import perf_counter_ns
from pathlib import Path
class Shadow:
 def __init__(self,out,root):
  self.out=out;self.root=root
  self.plan=json.loads((root/'cost_inputs/shadow.json').read_text())
  self.last={};self.mode='off';self.now=None
 def remember(self,n):
  self.ht=self.seed[0][n-1].clone();self.hd1=self.seed[1][n-1].clone()
 def forward(self,fn,owner,ids,pos,frame,width,args,kw):
  capturing=t.cuda.is_current_stream_capturing()
  if not capturing:return fn(owner,ids,pos,frame,*args,**kw)
  seed=width==4 and frame.forward_mode.is_draft_extend_v2()
  if seed:ht=frame.spec_info.hidden_states.clone()
  keep=[]
  def retain(mod,inp,out):keep.append(out[0])
  hook=owner.model.norm.register_forward_hook(retain)
  try:o=fn(owner,ids,pos,frame,*args,**kw)
  finally:hook.remove()
  if seed:self.seed=(ht,keep[0].clone())
  if frame.forward_mode.is_decode():self.last[width]=keep[0]
  return o
 def callback(self):
  if self.mode=='off':return
  hd=self.hd1 if self.m==1 else self.last[self.m+1][0]
  self.d.copy_(hd);self.u.copy_(self.ht)
  if self.mode=='prime':return
  self.graph[self.mode].replay()
  self.action=int(self.actions[self.mode].item())
 def setup(self,info):
  # Head and features beyond index 44 are computed on GPU.
  t.cuda.synchronize();t.cuda.reset_peak_memory_stats();mem=t.cuda.memory_allocated()
  self.now=info['model']
  self.par=p={k:t.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=t.float32) for k,x in np.load(self.root/'cost_inputs'/(self.now+'.npz')).items()}
  self.d=t.empty(4096,device='cuda',dtype=t.bfloat16);self.u=t.empty_like(self.d)
  self.base=t.empty(45,device='cuda');self.recd=t.empty((),device='cuda',dtype=t.int32)
  self.actions={};self.graph={};self.probs={}
  self.install(info)
  self.mode='prime';self.callback()
  def project():
   return p['d']@(self.d.float()-p['dm']),p['t']@(self.u.float()-p['tm'])
  def prepare():
   s=t.cat((self.base,*project()))
   return ((s-p['mu'])/p['std']).clamp(-8,8)
  def linear(x):return p['cl'][:,:-1]@x+p['cl'][:,-1]
  def mlp(x):return p['m2']@t.relu(p['m0']@x+p['m1'])+p['m3']
  def select(y):return (y[1].sigmoid()>=p['thr']).int()*self.recd
  self.parts=project,prepare,linear,mlp,select
  stream=t.cuda.Stream()
  stream.wait_stream(t.cuda.current_stream())
  with t.cuda.stream(stream):
   for _ in range(32):select(mlp(prepare()));select(linear(prepare()))
   for name,fn in [('linear',linear),('mlp',mlp)]:
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):
     y=fn(prepare());self.actions[name]=select(y);self.probs[name]=y
    self.graph[name]=graph
  t.cuda.current_stream().wait_stream(stream)
  t.cuda.synchronize()
  self.alloc=t.cuda.memory_allocated()-mem;self.peak=t.cuda.max_memory_allocated()-mem
 def install(self,info):
  self.base.copy_(self.base.new_tensor(info['h2']));self.recd.fill_(info['rec'])
 def micro(self):
  project,prepare,lin,mlp,sel=self.parts
  x=prepare();d,u=project();hd=self.hd1 if self.m==1 else self.last[self.m+1][0]
  y=lin(x);p=self.par
  parts=dict(read_d=lambda:hd.float(),read_t=lambda:self.ht.float(),copy=lambda:(self.d.copy_(hd),self.u.copy_(self.ht)),normalize=lambda:((x-p['mu'])/p['std']).clamp(-8,8),project=project,concat=lambda:t.cat((self.base,d,u)),linear=lambda:lin(x),mlp=lambda:mlp(x),select=lambda:sel(y),scalar=lambda:self.actions['linear'].item(),graph=lambda:self.graph['linear'].replay(),full=lambda:self.callback())
  parts['project32']=lambda:(p['dd']@(self.d.float()-p['dm']),p['tt']@(self.u.float()-p['tm']))

  probe=[]
  for name,fn in parts.items():
   for _ in range(32):fn()
   for j in range(9):
    a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
    t.cuda.synchronize();a.record();start=perf_counter_ns()
    for _ in range(64):fn()
    b.record();b.synchronize()
    probe.append(dict(name=name,rep=j,wall_us=(perf_counter_ns()-start)/64000,gpu_us=a.elapsed_time(b)*1000/64))
  return probe
 def run(self,branch,worker,batch,snap,h):
  info=self.plan[h];self.m=k=info['m'];rows=[];truth=info['expected']
  self.mode='off'
  ref=branch(worker,batch,snap,k)
  for name in ['raw_output','accepted','candidates','graph_width']:assert ref[name]==truth[name],(h,ref,truth)
  if self.now!=info['model']:self.setup(info)
  else:self.install(info)
  self.mode='prime';self.callback()
  checks={}
  for mode,expect in [('linear','linear'),('mlp','ml')]:
   self.mode=mode
   for _ in range(32):self.callback()
   val=self.probs[mode][1].sigmoid().item()
   checks[mode]=[val,info[expect],self.action]
   assert abs(val-info[expect])<.0005,(h,mode,val,info[expect])
   assert self.action==int(info[expect]>=info['threshold'])*info['rec']
  self.mode='linear';probe=self.micro()
  for rep in range(-2,10):
   seq=['off','linear','mlp']
   if rep%2:seq.reverse()
   j=(rep//2)%3
   for self.mode in seq[j:]+seq[:j]:
    t.cuda.reset_peak_memory_stats()
    a=branch(worker,batch,snap,k)
    for name in ['raw_output','accepted','candidates','state_after']:assert ref[name]==a[name]
    if rep>=0:rows.append(dict(a,rep=rep,mode=self.mode,action=self.action if self.mode!='off' else None))
  self.mode='off'
  return dict(position=0,hash=h,rows=rows,hp=checks,micro=probe,snapshot=snap.sha256,allocation=self.alloc,extra_peak=self.peak)
