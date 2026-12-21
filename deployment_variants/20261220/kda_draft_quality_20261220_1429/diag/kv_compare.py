"""Check which operator first changes after replacing a full feature GEMM with a shorter one."""
import os,json,sys
import torch
from pathlib import Path
from runner import put,read,dest,ids
from dflash_adapter import build,sample,feature_file,slice_prefix,DynamicCache,compare,compare_run,verify_equal
@torch.inference_mode()
def main():
 g=torch.cuda.get_device_properties(0)
 assert torch.cuda.device_count()==1 and g.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(g.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES']
 model,emb,head,info=build('cuda');log=[]
 for key in ['v3-speed8-096','v3-speed32-110','he-speed8-01','he-speed32-02']:
  p,c=feature_file(key);first,second=c['starts'][:2];cut=first['context'];end=second['context']
  cand=read('raw/D/'+key+'.json')['chains']
  cache=DynamicCache()
  # Explicitly change where history is cut without adding any future states.
  x=slice_prefix(p,0,end,'cuda');a=x[:,:cut].contiguous();b=x[:,cut:].contiguous()
  fc=model.fc;norm=model.hidden_norm
  full=fc(x);two=torch.cat((fc(a),fc(b)),dim=1)
  af=norm(full);at=norm(two)
  diff=dict(fc=compare(full,two),fc_norm=compare(af,at))
  m=model.layers[0].self_attn
  for name,fn in [('k_proj',m.k_proj),('v_proj',m.v_proj)]:
   # This second check isolates projection shape with the same full FC output.
   diff[name]=compare(fn(af),torch.cat((fn(af[:,:cut]),fn(af[:,cut:])),dim=1))
  def draft(s,feature,cache,ref):
   return sample(model,emb,head,feature,s['bonus'],s['context'],cache,ref=ref,inspect=True)
  ref0=draft(first,a,cache,True)
  inc=draft(second,b,cache,True)
  rebuilt=DynamicCache()
  ref=draft(second,x,rebuilt,True)
  actual=draft(second,x,DynamicCache(),False)
  for r,chain in zip([ref0,ref],cand[:2]):assert ids(r['ids'])==chain['candidate_sha']
  for k in ['keys','values']:
   t=getattr(cache.layers[0],k);v=getattr(rebuilt.layers[0],k)
   assert t.size(2)==v.size(2)==end
   diff[k+'_older']=compare(v[:,:,:cut],t[:,:,:cut])
   diff[k+'_newest']=compare(v[:,:,cut:],t[:,:,cut:])
  exact=compare_run(ref,actual)
  assert verify_equal(exact)
  log.append(dict(key=key,first=cut,second=end,delta=diff,official_incremental=compare_run(ref,inc),production_vs_official=exact,reference_chains=2))
  print('checked',key,[(k,v['neq']) for k,v in diff.items()],flush=True)
  del cache,rebuilt,inc,actual,ref,ref0,full,two,x,a,b,af,at
 put(dest/'check.json',log)
if __name__=='__main__':main()
