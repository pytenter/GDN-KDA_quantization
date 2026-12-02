"""Early fixed-token check using the same checkpoint and native kernels in a small GPU pool."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import argparse
import torch
from types import SimpleNamespace
import sglang.benchmark.one_batch as bench
from sglang.srt.server_args import ServerArgs
from sglang.srt.runtime_context import publish
from endpoint_protocol import LING_RUN
from study import KMODEL,ROOT,panel,read,save_json,digest
from ling_bench import RequestBank,detach_temporal
from kda_fast_state import FusedBank
from kda_fused_audit import trajectory
from mixed import sylvester
from plans import assets,methods
assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')=='ea000002-0000-4000-8000-000000000002'
torch.cuda.set_per_process_memory_fraction(.16)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
flags=list(read(LING_RUN/'control/REAL_MODEL_EXECUTION_CONTRACT.json')['common_server_args'])
for flag,val in [('--context-length','1024'),('--max-total-tokens','1024'),('--mem-fraction-static','.97')]:
 flags[flags.index(flag)+1]=val
flags+=['--model-path',str(KMODEL),'--cpu-offload-gb','18','--host','127.0.0.1','--port','32616']
ap=argparse.ArgumentParser()
ServerArgs.add_cli_args(ap)
args=ServerArgs.from_cli_args(ap.parse_args(flags))
def run(args,ports,bench_args,gpu_id,tp_rank):
 publish(args,role='scheduler')
 bench.initialize_moe_config();bench.initialize_fp8_gemm_config();bench.initialize_fp4_gemm_config()
 wrapper,tok=bench.load_model(args,ports,gpu_id,tp_rank)
 # SGLang caches absorption matrices as ordinary tensor attributes in addition to parameters.
 for module in wrapper.torch_runner.model.modules():
  for attr in ("w_kc","w_vc"):
   value=getattr(module,attr,None)
   if isinstance(value,torch.Tensor) and value.device.type=="cpu":setattr(module,attr,value.cuda())
 detach_temporal(wrapper.torch_runner.req_to_token_pool.mamba_pool)
 fit=assets('kda')
 model=SimpleNamespace(layers=sorted(fit),heads=16,shape=(16,128,128),H=sylvester(128,'cuda'))
 d=next(x for x in panel() if x['role']=='holdout')
 ids=tok(d['text'],add_special_tokens=False).input_ids[:128]
 rows={}
 with torch.inference_mode():
  from endpoint_protocol import FORMAL
  for name in FORMAL['kda']:
   m=methods('kda')[name]
   ref=trajectory(wrapper,tok,model,fit,m,RequestBank,ids,8)
   got=trajectory(wrapper,tok,model,fit,m,FusedBank,ids,8)
   rows[name]=dict(original=ref,fused=got,identical=ref==got)
   save_json(ROOT/'run/kda_fused/qualification/preflight/offloaded_all.json',dict(flags=flags,rows=rows,gpu=str(torch.cuda.get_device_properties(0).uuid),kernel_sha256=digest(ROOT/'kda_fast_state.py'),checkpoint_sha256=digest(ROOT/'run/kda/checkpoint_manifest.json'),weights_placement='only routed experts stored on CPU between layer calls',scope='early numerical check; CPU-offloaded weights, excluded from performance and formal admission'))
   print('offloaded preflight',name,ref==got,flush=True)
   assert ref==got
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
# The Ling module exposes the same A_log parameter under two names.
# The offloader creates equal temporary device copies for both names.
import sglang.srt.utils.offloader as offloader
native_offload=offloader.OffloaderV1.maybe_offload_to_cpu
def experts_only(self,layer):
 for sub in list(layer.modules()):
  if sub.__class__.__name__=="BailingMoE":
   native_offload(self,sub.experts)
 return layer
offloader.OffloaderV1.maybe_offload_to_cpu=experts_only
old_functional=offloader.functional_call
def functional(module,parameters,args,kwargs):
 return old_functional(module,parameters,args,kwargs,tie_weights=False)
offloader.functional_call=functional
bench.correctness_test=run
bench.main(args,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))
