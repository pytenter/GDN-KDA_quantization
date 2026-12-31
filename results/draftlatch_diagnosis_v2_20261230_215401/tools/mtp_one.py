"""One separate 4B rep0 on the already paired GSM input. No throughput result. Run only after main checkrc1=0."""
import os,sys,shutil,subprocess,json,difflib,hashlib,csv,statistics,fcntl
from pathlib import Path as P
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=1))
def apply(p,src,dest):
 assert sha(p)==sha(src)
 a=p.read_text();b=a
 for old,new in dest:
  assert b.count(old)==1,old
  b=b.replace(old,new)
 compile(b,p.name,'exec')
 with (base/'component.diff').open('a') as f:f.writelines(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+p.name,tofile='b/'+p.name))
 p.write_text(b)
root=P.cwd(); old=P(os.environ['PREV_RUN']);src=root/'deploy/4B'
assert (root/'checkrc1').read_text().strip()=='0' and (src/'out/long-SD/accepted.json').exists()
lock=open(root/'g1.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
site=read(old/'site.json');seal=read(root/'seal.json')
assert sha(src/'engine.sha256')==seal['code']['4B'][2]
subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=src,check=True)
base=root/sys.argv[1];assert base.parent==root and not base.exists()
ss=lambda *args:subprocess.check_output(['nvidia-smi','-i','1',*args,'--format=csv,noheader,nounits'],text=True).strip()
uid=site['devices'][1];assert uid==ss('--query-gpu=uuid')==seal['devices'][1]
assert not ss('--query-compute-apps=pid') and int(ss('--query-gpu=memory.used'))<600 and int(ss('--query-gpu=utilization.gpu'))<10
w=base/'deploy/4B';w.mkdir(parents=True)
for f in ['selected.pt','frozen.json','folds.json','warm.json','new-test.json','input-tokens.json']:shutil.copyfile(src/f,w/f)
shutil.copytree(root/'private',base/'private')
shutil.copytree(src/'src',w/'src')
for d in ['triton','nv']:
 p=root/'cache/1/4B'/d
 if p.exists():shutil.copytree(p,base/'cache/1/4B'/d)
(w/'out').mkdir();(w/'plans').mkdir()
# Read-only reference. Copy only the corresponding A1 request.
rid='early:speed8:GSM-412-t1:dl40:0.json'
ref=w/'out/first-AR/requests';ref.mkdir(parents=True);ar=rid.replace(':dl40:',':ar:')
shutil.copyfile(src/'out/first-AR/requests'/ar,ref/ar)
job=read(src/'plans/first-SD.json')['first-SD']
job['jobs']=[a for a in job['jobs']if a[1]=='dl40'and a[2]==0];assert len(job['jobs'])==1
job['meta']={k:v for k,v in job['meta'].items()if k.endswith(':dl40:0')}
job['methods']=['dl40']
plan=w/'plans/comp.json';save(plan,dict(comp=job))
apply(w/'src/v3_segments.py',src/'src/v3_segments.py',[
('        self.graphs_created=0','''        self.graphs_created=0
        self.markers=[[torch.cuda.Event(enable_timing=True,external=True) for j in range(7)]for i in range(depth-1)]
        self.trace_i=None
        from sglang.srt.layers.logits_processor import LogitsProcessor
        lm=LogitsProcessor._compute_lm_head
        capture=self
        def lm_probe(processor,*args,**kw):
            if capture.trace_i is None:return lm(processor,*args,**kw)
            events=capture.markers[capture.trace_i]
            events[1].record()
            y=lm(processor,*args,**kw)
            events[2].record()
            return y
        LogitsProcessor._compute_lm_head=lm_probe
    def probe_summary(self,k):
        if k<2:return []
        self.markers[k-2][-1].synchronize()
        rows=[]
        for m in range(k-1):
            es=self.markers[m]
            v=[es[i].elapsed_time(es[i+1])*1000 for i in range(6)]
            assert min(v)>=0 and v[0]>0 and v[1]>0
            rows.append(v)
        return rows'''),
('            fb.input_ids=self.tokens[:,i].flatten()','''            self.trace_i=i
            events=self.markers[i]
            events[0].record()
            fb.input_ids=self.tokens[:,i].flatten()'''),
('            if keep:\n                self.logits', '''            events[3].record()
            self.trace_i=None
            if keep:
                self.logits'''),
('            self.eagle.draft_topk1_postprocess','''            events[4].record()
            self.eagle.draft_topk1_postprocess'''),
('            carry=out.hidden_states\n        self.carry.copy_(carry)','''            events[5].record()
            carry=out.hidden_states
        self.carry.copy_(carry)
        events[6].record()''')])
apply(w/'src/online3.py',src/'src/online3.py',[('        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))','''        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))
        if "ticks" in active:active["mtp_probe"]=segments.probe_summary(width-1)''')])
(w/'engine.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(w))+'\n'for f in sorted(w.rglob('*'))if f.is_file() and 'out'not in f.relative_to(w).parts))
env=dict(os.environ,DL_GPU='1',DL_UUID=uid,CUDA_VISIBLE_DEVICES=uid,DL_ROOT=str(base),DL_MODEL_PATH=site['models']['4B']['path'],DL_RUN_TAG=sha(w/'engine.sha256'),DL_PY=site['python'],DL_PLAN_SHA=sha(plan))
print('4B one diagnostic started',flush=True)
with (base/'engine.log').open('xb')as f:
 subprocess.run(['bash','src/engine.sh','4B','comp','first-AR','v2','m1formal','1024'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
p=w/'out/comp';q=src/'out/first-SD'
assert read(p/'manifest.json')['gpu_uuid']==uid and read(p/'complete.json')['passed']
a=read(p/'requests'/rid);b=read(q/'requests'/rid)
for c in ['ids','input_sha256','finish','verify_count','output_tokens']:assert a[c]==b[c]
r=read(p/'rounds'/rid);s=read(q/'rounds'/rid);assert len(r)==len(s)
vs=[]
for i,(x,y)in enumerate(zip(r,s)):
 for c in ['dl_chain','before','after','accepted','k','decisions','actions','graph','verify_width']:assert x[c]==y[c]
 assert len(x['mtp_probe'])==x['k']-1
 for j,v in enumerate(x['mtp_probe']):vs.append([i,j+2,*v,sum(v)])
with (base/'components_us.csv').open('w')as f:
 c=csv.writer(f);c.writerow('round position mtp_pre_head lm_head post_head keep_copy top1 carry_copy total'.split());c.writerows(vs)
result=dict(model='4B',input_id=5,standalone_graph_probe=True,rounds=len(r),steps=len(vs),output_matches=True,chains_match=True,sha=sha(base/'components_us.csv'),patch=sha(base/'component.diff'))
save(base/'proof.json',result);print('verified',len(vs),'mean us',[round(statistics.mean(u),3)for u in list(zip(*vs))[2:]])
