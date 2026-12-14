"""Diagnostic fork of real free-running trajectories. Not for request-throughput reporting."""
from time import perf_counter_ns
from collections import defaultdict
from copy import copy
from hashlib import sha256
from prepare import read,file_hash,ids_hash
from plan import write
from paired_deep import Snapshot
import attention

def attach(torch,eagle,root,control,methods,forward,seeds,previous,feedback,last_depth):
    from sglang.srt.managers.scheduler import Scheduler
    from hibana_feedback import HibanaFeedback
    native_status=Scheduler.get_internal_state
    previous_run=next((root.parents[1]/'base/results/online-primary-r0').glob('manifest.json')).parent
    (root/'cross').mkdir(exist_ok=True)
    issued=defaultdict(list)
    hist=defaultdict(HibanaFeedback)
    cuts={};details=defaultdict(list);archives={}
    def fork(obj):
        ret=copy(obj)
        for k,x in vars(obj).items():
            if torch.is_tensor(x):setattr(ret,k,x.clone())
        return ret
    def capture(worker,batch,*a,**kw):
        if len(batch.reqs)!=1 or not batch.forward_mode.is_decode():
            return forward(worker,batch,*a,**kw)
        req=batch.reqs[0];rid=req.rid
        if not rid.startswith('early:') or ':warm-' in rid:return forward(worker,batch,*a,**kw)
        _,group,key,src,rep=rid.split(':')
        tok=issued[rid]
        prefix=int(batch.seq_lens[0])
        pos=prefix-len(req.origin_input_ids)+1
        if not tok:
            tok.append(int(batch.spec_info.bonus_tokens[0]))
            archived=read(previous_run/'requests'/(rid+'.json'))
            raw=previous_run/'rounds'/(rid+'.json')
            assert file_hash(raw)==archived['rounds_sha256'] and ids_hash(req.origin_input_ids)==archived['input_sha256']
            reference=archived['ids']
            assert ids_hash(reference)==archived['output_sha256']
            archives[rid]=reference
            # Predefined, evenly spaced interior cuts on each policy's own trajectory.
            points=[s['before'] for s in read(raw) if 3<=s['before']<=len(reference)-12]
            cuts[rid]={points[(2*i+1)*len(points)//16] for i in range(8)} if points else set()
        assert pos==len(tok) and tok[-1]==int(batch.spec_info.bonus_tokens[0])
        if pos in cuts[rid]:
            matches=tok==archives[rid][:pos]
            probe=dict(key=key,source=src,position=pos,prefix=ids_hash(list(req.origin_input_ids)+tok),
                       archived_exact=matches,rows=[])
            snap=Snapshot(torch,worker,batch,prefix,attention.LAYERS,control['extend'][4]['layer'],False,8,16)
            probe['snapshot']=snap.sha256;probe['ring']=snap.initial_ring
            for rep in range(3):
                order=sorted(methods,key=lambda method:sha256(f'cross-v1:{rid}:{pos}:{rep}:{method}'.encode()).digest())
                for j,method in enumerate(order):
                    tmp=f'early:{group}:fork-{key}:{method}:0'
                    b=fork(batch)
                    b.spec_info=fork(batch.spec_info)
                    b.reqs=[copy(req)];b.reqs[0].rid=tmp
                    seeds[tmp]=seeds[rid].clone()
                    feedback[tmp]=copy(hist[rid])
                    control['apply'](worker,7)
                    snap.restore()
                    torch.cuda.synchronize()
                    t=perf_counter_ns()
                    result=forward(worker,b,*a,**kw)
                    torch.cuda.synchronize()
                    ns=perf_counter_ns()-t
                    entry=result.early_record
                    n=int(result.accept_lens[0])
                    out=result.next_token_ids.reshape(-1)[:n].tolist()
                    assert int(result.new_seq_lens[0])==prefix+n and 1<=n<=1+entry['k']
                    probe['rows'].append(dict(method=method,repeat=rep,order=j,k=entry['k'],wall_ns=ns,output=out,
                        actions=entry['actions'],checks=entry['decisions'],segments=entry['bursts'],
                        switch_ns=entry['switch_ns'],sync_ns=entry['sync_ns'],state_after=snap.ring()))
                    for obj in (seeds,feedback,previous,last_depth):obj.pop(tmp,None)
            snap.restore();snap.check()
            details[rid].append(probe)
        result=forward(worker,batch,*a,**kw)
        n=int(result.accept_lens[0])
        tok.extend(result.next_token_ids.reshape(-1)[:n].tolist())
        hist[rid].observe(result.early_record['k'],n-1)
        return result
    def status(self,*a,**kw):
        out=native_status(self,*a,**kw)
        for rid in list(issued):
            z=details.pop(rid,[])
            write(root/'cross'/(rid+'.json'),dict(rows=z,planned=sorted(cuts.pop(rid)),compared=[r['position'] for r in z],
                    prefix_matches=sum(x['archived_exact'] for x in z),original=ids_hash(archives.pop(rid))))
            issued.pop(rid);hist.pop(rid)
        return out
    Scheduler.get_internal_state=status
    eagle.EAGLEWorkerV2.forward_batch_generation=capture
