import os,shutil,json,hashlib,subprocess,difflib
from pathlib import Path as P
def read(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,indent=1,sort_keys=True)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rep(s,a,b):
 assert s.count(a)==1,(a,s.count(a))
 return s.replace(a,b)
def patch(f,fn):
 old=f.read_text()
 new=fn(old)
 compile(new,f.name,'exec')
 (f.parents[1]/(f.stem+'.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+f.name,tofile='b/'+f.name)))
 f.write_text(new)
def controller(s):
 s=rep(s,'        main_heads(cfg)',"""        main_heads(cfg)
        self.cpu_action=torch.empty((),dtype=torch.long,pin_memory=True)
        self.ready=torch.cuda.Event()""")
 return rep(s,"        key=runtime_key(arm,tau)",'''        key=runtime_key(arm,tau)
        if active["method"]=="dlpipe":
            from time import perf_counter_ns
            need(arm=="single104" and tau=="0.40","pipe mode")
            for m in range(1,15):
                if m==14:
                    active["actions"].append(15)
                    piece(14,15,True)
                    return 15
                graph,out,_,_=self.graphs[(*key,m)]
                ev("feature",self.seg.p_only[m-1].replay)
                ev("predict",graph.replay)
                self.cpu_action.copy_(out,non_blocking=True)
                self.ready.record()
                # Both decisions require token m+1. No future token is used for deciding.
                piece(m,m+1,True)
                t=perf_counter_ns()
                self.ready.synchronize()
                a=int(self.cpu_action.item())
                b=perf_counter_ns()
                active["sync_ns"]+=b-t
                if "marks" in active: active["reads"].append((t,b))
                active["decisions"].append(m)
                active["actions"].append(a)
                need(a in (-1,m+1),"invalid pipe decision")
                if a>0:return a
            raise AssertionError("max depth")''')
def online(s):
 if "assert set(plan['methods'])==" in s:
  s=rep(s,"{'linearTau11','dl40','svip-tuned'}","{'dlwait','dlpipe','dl40','svip-tuned'}")
 s=rep(s,'    def ev(label,fn):','''    from smalltrace import Recorder
    rec=Recorder(torch)
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    native_replay=FullCudaGraphBackend.replay
    @wraps(native_replay)
    def measured(g,*args,**kwargs):
        if rec.stack and rec.stack[-1] in ('target_verify','draft_extend'):
            return rec.call(active,rec.stack[-1]+'_graph',lambda:native_replay(g,*args,**kwargs))
        return native_replay(g,*args,**kwargs)
    FullCudaGraphBackend.replay=measured
    def ev(label,fn):
        if active is not None and "marks" in active:
            return rec.call(active,label,fn)''')
 s=rep(s,'        return value\n\n    def decision','''        if "marks" in active: active["reads"].append((t,perf_counter_ns()))
        return value

    def decision''')
 s=rep(s,'            k=dl.chain(arm,tau,active,ev,scalar,piece)','''            k=dl.chain(arm,tau,active,ev,scalar,piece)
            if method=="dlwait" and k<15:
                # Diagnostic only. Real SVIP entropy graph, threshold and scalar fence,
                # no change to the selected depth, no new candidate.
                ev("feature",segments.entropy[k-1].replay)
                val=ev("predict",lambda:rules.output(group,"svip-tuned",k))
                active["extra_read"]=scalar(val)''')
 s=rep(s,'        audited=mode==','''        if cells[-1]=="0" and not key.startswith("warm-"):
            rec.start(record)
        audited=mode==''')
 s=rep(s,'            record["forward_wall_ns"]=', '''            if "marks" in record:rec.tag(record,"forward-")
            record["forward_wall_ns"]=''')
 s=rep(s,'        if profiling and records:', '''        rec.finish(records)
        if profiling and records:''')
 # Capture candidates only for separate untimed diagnosis. Place copy after target graph? 
 # Clone before verify for safe storage. Identical cost for all methods.
 s=rep(s,"if dl_track:active['dl_chain']","if dl_track or 'marks' in active:active['dl_chain']")
 s=rep(s,"if dl_track:log['dl_chain']","if dl_track or 'dl_chain' in log:log['dl_chain']")
 return s
