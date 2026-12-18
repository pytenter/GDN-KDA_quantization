"""Reproduce the first differing layer without any cache, hidden state, or speculative algorithm."""
import json,os,sys,torch,hashlib
from pathlib import Path
from safetensors import safe_open
from sgl_kernel import gemma_rmsnorm
from torch.nn.functional import linear
m=Path(os.environ['MOTIVATION_ROOT'])/'models/Qwen3.5-9B'
cfg=json.loads((m/'config.json').read_bytes())['text_config']
mapping=json.loads((m/'model.safetensors.index.json').read_bytes())['weight_map']
def get(k,idx=None):
 name='model.language_model.'+k+'.weight'
 with safe_open(str(m/mapping[name]),framework='pt',device='cpu')as f:
  a=f.get_tensor(name) if idx is None else f.get_slice(name)[idx:idx+1]
 return a.cuda()
def diff(u,v):
 d=(u.double()-v.double())
 return dict(ne=int((d!=0).sum()),max=float(d.abs().max()),rel=float(d.norm()/v.double().norm()))
def hh(v):return hashlib.sha256(v.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
assert torch.cuda.device_count()==1
gate='layers.0.linear_attn.in_proj_'
y=torch.cat([get(gate+s)for s in ('qkv','z')],dim=0).contiguous()
norm=get('layers.0.input_layernorm')
f=Path(sys.argv[1])
doc=json.loads((f/'cross/speed32-he-speed32-02-lean11-1.json').read_bytes())
a,b=doc['rows'][:2]
xid=a['candidates'][0]
gold=doc['measurements'][0]['stats']
assert a['candidates'][:3]==b['candidates'] and xid==1076
x=gemma_rmsnorm(get('embed_tokens',xid),norm,cfg['rms_norm_eps'])
assert y.shape[1]==x.shape[1]==4096 and y.dtype==x.dtype==torch.bfloat16
ref=x.cpu().double()@y.cpu().double().T
def compare(u,v):
 cd=diff(u,v)
 return dict(**cd,u_vs_double=diff(u.cpu(),ref),v_vs_double=diff(v.cpu(),ref),u_vs_rounded=diff(u.cpu(),ref.bfloat16()),v_vs_rounded=diff(v.cpu(),ref.bfloat16()))
back=torch.backends.cuda.matmul
start=back.allow_bf16_reduced_precision_reduction
ans=dict(torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0),shape=list(y.shape),input_hash=hh(x),original_reduced=start,reference=gold.get('reference'),rows=[])
for allow in [True,False]:
 back.allow_bf16_reduced_precision_reduction=allow
 raw={}
 for i in range(1,17):
  X=x.repeat(i,1)
  raw[i]=linear(X,y)[:1].clone()
 rows={str(i):dict(digest=hh(z),relative_shift_from_w4=diff(z,raw[4])['rel'],vs_rounded=diff(z.cpu(),ref.bfloat16())) for i,z in raw.items()}
 summary=compare(raw[4],raw[3])
 assert torch.equal(raw[3],linear(torch.cat((x,torch.zeros_like(x.repeat(2,1))),0),y)[:1])
 res=dict(allow=allow,rows=rows,w4_vs_w3=summary)
 res['sample_matching']=all(float(raw[4][r,c])==u and float(raw[3][r,c])==v and abs(float(ref[r,c])-w)<1e-7 for r,c,u,v,w in gold['reference']['samples'])
 res['signature']=summary['ne']==gold['0.qkvz']['ne'] and abs(summary['rel']-gold['0.qkvz']['rel'])<1e-7 and summary['max']==gold['0.qkvz']['max']
 ans['rows'].append(res)
 print(allow,summary,res['sample_matching'],res['signature'])
back.allow_bf16_reduced_precision_reduction=start
os.umask(0o077)
Path('comparison.json').write_text(json.dumps(ans,indent=2))
