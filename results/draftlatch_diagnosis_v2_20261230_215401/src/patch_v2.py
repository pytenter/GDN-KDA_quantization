from pathlib import Path
import difflib,hashlib
def patch(p):
 orig=s=p.read_text()
 def swap(x,y,count=1):
  nonlocal s
  assert s.count(x)==count,(x,s.count(x));s=s.replace(x,y)
 swap('        setup_p0(True)','''        setup_p0(True)
        from v2probe import install_ar
        install_ar()''',2)
 swap('    def ev(label,fn):','''    from v2probe import Events
    rec=Events(torch)
    fence=[None]
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    from sglang.srt.speculative import eagle_worker_common as common
    replay0=FullCudaGraphBackend.replay
    @wraps(replay0)
    def graph(g,*aa,**kw):
        if rec.stack and rec.stack[-1] in ("target_verify","draft_extend"):
            return rec.wrap(active,rec.stack[-1]+"_graph",lambda:replay0(g,*aa,**kw))
        return replay0(g,*aa,**kw)
    FullCudaGraphBackend.replay=graph
    prepare0=common.eagle_prepare_for_verify
    @wraps(prepare0)
    def prepare(*aa,**kw):
        if rec.stack and rec.stack[-1]=="target_verify":
            return rec.wrap(active,"prepare",lambda:prepare0(*aa,**kw))
        return prepare0(*aa,**kw)
    common.eagle_prepare_for_verify=prepare
    def ev(label,fn):
        if active is not None and "ticks" in active:return rec.wrap(active,label,fn)''')
 swap('        control["apply"](self,3)\n        print("EARLY_SEGMENTS_READY"', '''        control["apply"](self,3)
        fence[0]=torch.cuda.Event(enable_timing=False)
        fence[0].record()
        assert len(segments.graphs)==14 and len(segments.entropy)==14
        for g in ("speed8","speed32"):
            assert len({rules.ready[g,"svip-tuned",j][1].data_ptr() for j in range(1,15)})>=1
        print("EARLY_SEGMENTS_READY"''')
 swap('        return value\n\n    def decision','''        if "ticks" in active:active["reads"].append((t,perf_counter_ns()))
        return value

    def decision''')
 swap('            k=dl.chain(arm,tau,active,ev,scalar,piece)','''            k=dl.chain(arm,tau,active,ev,scalar,piece)
            if k<15:
                if method in ("extraB","extraD"):
                    ev("extra_entropy",segments.entropy[k-1].replay)
                    extra=ev("extra_threshold",lambda:rules.output(group,"svip-tuned",k))
                    if method=="extraD":active["extra_read"]=scalar(extra)
                elif method=="extraC":
                    if "ticks" in active:tm=perf_counter_ns()
                    fence[0].record(torch.cuda.current_stream())
                    fence[0].synchronize()
                    if "ticks" in active:active["reads"].append((tm,perf_counter_ns()))
            if "ticks" in active:rec.mark(active,"handoff")''')
 swap('        if dl_track:active[\'dl_chain\']','        if dl_track or "ticks" in active:active[\'dl_chain\']')
 swap('        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))','''        result=ev("target_verify",lambda:native_verify(self,batch,*a,**kw))
        if "ticks" in active and active["method"] in ("extraB","extraD") and width<16:
            # The entropy and threshold buffers belong to this step. Clone only AFTER verify.
            j=width-1;g=active["group"]
            active["extra_snapshot"]=(segments.tokens[0,j-1].clone(),segments.values[0,j-1,4].clone(),rules.ready[g,"svip-tuned",j][1].clone())
            active["svip_bound"]=float(config["bounds"][g]["svip-tuned"])''')
 swap('        audited=mode==','''        if cells[-1]=="0" and not key.startswith("warm-"):rec.begin(record)
        audited=mode==''')
 swap('            record["forward_wall_ns"]=', '''            if "ticks" in record:rec.mark(record,"forward-")
            record["forward_wall_ns"]=''')
 swap('        if profiling and records:', '''        if rec.origin is not None:rec.finish([z for zs in records.values() for z in zs])
        if profiling and records:''')
 swap("                if dl_track:log['dl_chain']", "                if dl_track or 'dl_chain' in log:log['dl_chain']")
 # Exact same AR, output and stop on all repetitions; no sync/logging in the timing path.
 swap("    write(fn,result)\n    print(\"EARLY_ONLINE\"",'''    if rep!=0:
        ref0=read(out/"requests"/f"early:{g}:{key}:{method}:0.json")
        assert result["ids"]==ref0["ids"] and result["finish"]==ref0["finish"] and result["input_sha256"]==ref0["input_sha256"]
    if method!="ar":
        def sig(z):
            return (z['before'],z['after'],z['k'],z['accepted'],z['verify_width'],z['actions'],z['decisions'])
        route0='dl40' if method in ('extraB','extraC','extraD') else method
        baseline=read(out/'rounds'/f'early:{g}:{key}:{route0}:0.json')
        assert [sig(x) for x in rows]==[sig(x) for x in baseline]
        if rep==0:assert all(x["dl_chain"]==y["dl_chain"] for x,y in zip(rows,baseline))
    write(fn,result)
    print("EARLY_ONLINE"''')
 compile(s,p.name,'exec')
 (p.parents[1]/'v2.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile='a/online3.py',tofile='b/online3.py')))
 p.write_text(s)
