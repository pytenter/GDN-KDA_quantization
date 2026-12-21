"""Small instrumentation around the unmodified paired pilot, with no update to teacher weights."""
import verified
import os,sys,time,torch,json
from pathlib import Path
from runner import put,read
import pilot
from ling_head import load_ling,Config,paired_loss,sha,BASE_SHA
from safetensors.torch import load_file
def freeze_hash(m):
 import hashlib
 return [hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for t in [m.embedding,m.lm,m.get('mlp.gate.expert_bias')]]
def inspect():
 root=Path(os.environ['RUN'])
 groups,_=pilot.catalog(root/'features',Config())
 plan=list(pilot.plan_for(groups['train'],4,16,446))
 m=load_ling(os.environ['P2_TARGET'],os.environ['BASE'],'cuda')
 assert not m.embedding.requires_grad and not m.lm.requires_grad and not m.get('mlp.gate.expert_bias').requires_grad
 p,s=plan[0];x,h=pilot.read_doc(p,m);starts=torch.tensor(s,device='cuda')
 # Verify gradient from position 4 into the first recurrence and first local key.
 real=m.fuse;states=[];keys=[];kv=m.kv
 def observe(*a):
  t=real(*a);t.retain_grad();states.append(t);return t
 def taps(*a):
  k,v=kv(*a);k.retain_grad();keys.append(k);return k,v
 m.fuse=observe;m.kv=taps
 logits=m.rollout(x,h,starts,4,True)
 loss=torch.nn.functional.cross_entropy(logits[:,3].float(),x[starts+3]);loss.backward()
 result=dict(step4_ce=float(loss.detach()),fusion_grad=float(m.get('eh_proj.weight').grad.norm()),first_chain_input_grad=float(states[1].grad.float().norm()),first_chain_key_grad=float(keys[1].grad.float().norm()))
 assert all(0<v<float('inf') for v in result.values()) and all(t.grad is None for t in (m.lm,m.embedding,m.get('mlp.gate.expert_bias')))
 put('results/gradient.json',result)
 print(result,flush=True)
original=pilot.learn
def measure(m,plan,recurrent,beta,lr,out,accum):
 assert len(plan) in (512,4) and accum==2
 fixed=freeze_hash(m)
 torch.cuda.synchronize();begin=time.monotonic()
 r=original(m,plan,recurrent,beta,lr,out,accum)
 torch.cuda.synchronize();seconds=time.monotonic()-begin
 assert freeze_hash(m)==fixed and r['trainable']==316604672
 check=load_file(str(out/'model-mtp.safetensors'))
 assert len(check)==403
 bias='model.layers.24.mlp.gate.expert_bias'
 assert torch.equal(check[bias],load_file(os.environ['BASE'])[bias])
 result=dict(seconds_incl_export=seconds,train_peak_bytes=torch.cuda.max_memory_allocated(),unchanged_shared_and_bias=True,frozen_sha=fixed)
 put(out/'measure.json',result)
 return dict(r,**result)
pilot.learn=measure
if __name__=='__main__':
 torch.set_float32_matmul_precision('highest')
 torch.manual_seed(446)
 import instrument
 assert read('results/service.json')['table_sha']==sha('private/rope.pt')
 instrument.install('private/rope.pt')
 if sys.argv[1:]==['--inspect']:inspect()
 else:pilot.main()
