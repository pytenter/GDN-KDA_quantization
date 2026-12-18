"""Natural EOS examples chosen before the follow-up, never counted as a new performance result."""
from initial import *
import shutil
dst=Q/sys.argv[1];dst.mkdir();src=dst/'src'
shutil.copytree(H/'src',src,ignore=shutil.ignore_patterns('__pycache__'))
for f in ['new-test.json','input-tokens.json','config.json','fit.json','folds.json','run.sh']:shutil.copyfile(H/f,dst/f)
keys=['he-speed32-06','he-speed32-17','he-speed8-00','he-speed8-29']
tasks={'probe':{'band':'speed32','rep':0,'device':1,'keys':keys,'mode':'test'}}
(dst/'tasks.json').write_text(json.dumps(tasks))
f=src/'online3.py';s=f.read_text()
def one(s,a,b):
 assert s.count(a)==1
 return s.replace(a,b)
s=one(s,"    assert all(c['group']==band for c in cases)",'    assert set(c["group"] for c in cases)=={"speed8","speed32"}')
s=one(s,"    if phase=='hi':\n        jobs=[]",'''    if phase=='precision':
        bykey={q['key']:q for q in cases}
        assert cap==4096
        jobs=[(bykey[k],method,0) for j,k in enumerate(taskcfg['keys']) for method in ('lean11','svip-plus')[::1 if j%2==0 else -1]]
    if phase=='hi':
        jobs=[]''')
s=one(s,"else cfg['methods'][g]):",'else ["lean11","svip-plus"]):')
s=one(s,'    runner.install()\n    control={}', '''    runner.install()
    from sglang.srt.models import qwen3_5 as _q
    def instrument(klass):
        orig=klass.forward
        @wraps(orig)
        def forward(self,*a,**kw):
            fb=kw.get("forward_batch",a[3] if len(a)>3 else None)
            if self.layer_id>=32 or fb is None or not fb.forward_mode.is_target_verify():return orig(self,*a,**kw)
            prev=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            assert prev
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
            try:
                assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                y=orig(self,*a,**kw)
                if torch.cuda.is_current_stream_capturing():
                    print("REDUCTION_OFF_VERIFY",self.layer_id,y[0].shape[0],flush=True)
                return y
            finally:torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prev
        klass.forward=forward
    for which in (_q.Qwen3_5LinearDecoderLayer,_q.Qwen3_5AttentionDecoderLayer):instrument(which)
    control={}''')
compile(s,str(f),'exec');f.write_text(s)
