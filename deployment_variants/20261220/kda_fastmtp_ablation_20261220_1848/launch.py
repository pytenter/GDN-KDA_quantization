import hashlib,json,os,sys,time,torch
from pathlib import Path
from safetensors import safe_open
import verified,instrument,ling_head,pilot,sweep,design
from runner import read,put
from ling_head import sha
from torch.nn import functional as F
e=os.environ
orig=Path(e["FZ"]);pr=orig/"private"; paired=pr/"paired"
features=Path(e["FEATURES"]);base=Path(e["BASE"]);old=Path(e["OLD_R4"])
expected=read(paired/"R4/done.json")
assert sha(pr/"rope.pt")=="7cab5ce3fd78e19816434eee387336532db6f5397066bdc20fed10961ef74a7f"==read(orig/"results/service.json")["table_sha"]
instrument.install(pr/"rope.pt")
torch.set_float32_matmul_precision("highest")
assert e["SPARE_UUID"]==sweep.gpu_check()
assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==e["SPARE_UUID"]
def verify_digest():
 conf=read(paired/"config.json")
 assert sha(base)==conf["base"]==sweep.BASE
 assert sha(old)==expected["sha256"]=="719639fc0051615033ebeae2c684914f50a5db25aa770d99d39b6c6663704f53"
 assert sha(e["PLAN"])==conf["schedule_sha"]=="0777cd8a1afc304e67f23f6a2153d418b4460db12bf5f80a02fa98ec1453bc19"
 assert all(sha(Path(e["ENGINE"])/name)==h for name,h in conf["code"].items())
 feat=read(orig/"results/features.json")
 fp=hashlib.sha256()
 for p in sorted(features.glob("*.safetensors")):
  fp.update((p.stem+sha(p)).encode())
  with safe_open(p,framework="pt") as f:assert f.metadata()["signature"]==feat["signature"]
 assert fp.hexdigest()==conf["feature_sha"]=="9981c60f181201cfc7fa48751baf7a5fa56a8d412194b4a68d7fb60db4ae1d23"
 assert feat["short_excluded"]==3 and feat["eligible"]==dict(train=512,dev=64)
 g,ex=pilot.catalog(features,ling_head.Config()); assert not ex
 order=list(pilot.plan_for(g["train"],512,16,446))
 assert sum(len(ss) for _,ss in order)==8126
 assert ''.join(json.dumps([p.stem,s])+'\n' for p,s in order)==Path(e["PLAN"]).read_text()
 hist={}
 for arm,m,h in [('A',1.66015625,'fa8d3f31a235809fb9ee35224071f8359e93a5d36fc3d340f653756097326b3a'),('R4',1.94140625,'f8a8592460d3dcfa20dee8a4aad899f85586754c514ec89c617839ea601d2800')]:
  f=paired/arm/"dev.csv";assert sha(f)==h;v=sweep.metrics(f)
  assert v['pooled_L15']==m and v['dev_docs']==64 and v['dev_starts']==256
  hist[arm]=dict(v,sha=h)
 assert hist['A']['dev_hash']==hist['R4']['dev_hash']
 put("results/historical.json",dict(hist=hist,feature=feat,feature_sha=fp.hexdigest(),schedule_sha=conf['schedule_sha'],checks=len(Path('private/checks.log').read_text().splitlines()),A=sha(base),R4=sha(old)))
 print("historical training and dev",hist,flush=True)
 return order,g
def freeze(m):
 return [hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for t in [m.embedding,m.lm,m.get('mlp.gate.expert_bias')]]
def smoke():
 order,g=verify_digest()
 import service_check
 assert Path("private/rope.pt").is_symlink() and Path("private/rope.pt").is_file()
 service_check.go(orig/'ops/serv1')
 m=ling_head.load_ling(e['P2_TARGET'],base,"cuda","full",sweep.BASE)
 assert len(m.w)==403 and sum(v.numel() for v in m.parameters() if v.requires_grad)==316604672
 assert freeze(m)==expected["frozen_sha"]
 assert all(not x.requires_grad for x in (m.lm,m.embedding,m.get("mlp.gate.expert_bias")))
 p,s=order[0];x,h=pilot.read_doc(p,m);pp=next(b for a,b,c in g['train'] if a==p)
 b=pp+1; out=[]
 for d in (2,4,6,8):
  torch.cuda.reset_peak_memory_stats();m.zero_grad(set_to_none=True)
  a=torch.tensor([b],device="cuda")
  orig_f,orig_k=m.fuse,m.kv;chain=[];keys=[]
  def tap(t,z):
   if len(chain)==1:assert torch.equal(t,x[a-1]) and torch.equal(z,h[a-2])
   val=orig_f(t,z);val.retain_grad();chain.append(val);return val
  def kt(X,positions):
   if len(keys)==1:assert torch.equal(positions,a-2)
   k,v=orig_k(X,positions);k.retain_grad();keys.append(k);return k,v
  m.fuse,m.kv=tap,kt
  pred=m.rollout(x,h,a,d,True)
  m.fuse,m.kv=orig_f,orig_k
  with torch.no_grad():
   cut=m.rollout(x[:b+d-1],h[:b-1],a,d,True)
   assert torch.equal(pred,cut) and torch.isfinite(pred).all()
   early=m.rollout(x[:b],h[:b-1],a,1,False)
   assert torch.equal(early[:,0],pred[:,0])
  ce=F.cross_entropy(pred[:,-1].float(),x[a+d-1]);ce.backward()
  grads=[float(t.grad.float().norm()) for t in (chain[1],keys[1],m.get("eh_proj.weight"))]
  assert all(0<v<float('inf') for v in grads)
  del chain,keys,pred,cut
  m.zero_grad(set_to_none=True)
  starts,w=design.tile(pp+1,len(x),s,d,p.stem,446)
  loss=design.loss(m,x,h,starts,w,.6);loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
  assert norm>0 and torch.isfinite(loss)
  out.append(dict(R=d,first_fusion_key_projection_grad=grads,tiled_ce=float(loss.detach()),labels=sum(map(sum,w)),grad_norm=float(norm),cut_exact=True,first_exact=True,peak=torch.cuda.max_memory_allocated()))
  print(out[-1],flush=True)
 assert freeze(m)==expected["frozen_sha"]
 put("results/smoke.json",out)
 del m
 import gc
 gc.collect();torch.cuda.empty_cache()
 m=ling_head.load_ling(e['P2_TARGET'],base,"cuda","frozen",sweep.BASE)
 path=Path('private')/('A_check_%d.csv'%time.time_ns())
 pilot.evaluate(m,g['dev'],4,path)
 assert path.read_bytes()==(paired/'A/dev.csv').read_bytes()
 put("results/A_recheck.json",dict(sha=sha(path),**sweep.metrics(path)))
if __name__=="__main__":
 if sys.argv[1:]==["smoke"]:smoke()
 else:
  export=ling_head.NextN.export
  def checked(m,path):
   assert freeze(m)==expected["frozen_sha"]
   return export(m,path)
  ling_head.NextN.export=checked
  sweep.main()
