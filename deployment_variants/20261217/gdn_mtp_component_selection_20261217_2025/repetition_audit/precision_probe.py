"""Create an isolated verification-only BF16 reduction intervention. Never import in a benchmark."""
from initial import *
import subprocess
subprocess.run([sys.executable,'-B','build_probe.py',sys.argv[1]],check=True)
dst=Q/sys.argv[1]
f=dst/'src/taps.py'
s=f.read_text()
a='   y=f(self,*a,**kw)'
assert s.count(a)==1
s=s.replace(a,'''   fb=kw.get('forward_batch',a[3] if len(a)>3 else None)
   intervene=kind=='mlp' and self.layer_id<32 and fb is not None and fb.forward_mode.is_target_verify()
   if intervene:
    old=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert old
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    try:
     assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
     y=f(self,*a,**kw)
     if torch.cuda.is_current_stream_capturing():
      if self.layer_id in [0,31]:print("REDUCTION_OFF_VERIFY",self.layer_id,y[0].shape[0],flush=True)
    finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old
   else:y=f(self,*a,**kw)''')
f.write_text(s)
f=dst/'src/online3.py';s=f.read_text()
s=s.replace('        active["logit_top2"]=', '        active["verify_argmax"]=logits.argmax(-1).tolist()\n        active["logit_top2"]=')
s=s.replace('                record[\'argmax\']=out.logits_output.next_token_logits.argmax(-1).tolist()', '                record["argmax"]=record["verify_argmax"]')
assert s.count('verify_argmax')==2
f.write_text(s)
f=dst/'old.json';doc=rd(f)
for row in doc.values():
 row['positions']=[1]
 row['cap']=max(64,row['cap'])
f.write_text(json.dumps(doc))
for f in (dst/'src').glob('*.py'):compile(f.read_text(),f.name,'exec')
