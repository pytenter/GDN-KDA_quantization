"""Patch only the new methods into the SHA-pinned r2 engine."""
from pathlib import Path
import shutil
def attach(f,patch):
 shutil.copyfile(Path(__file__).with_name('window_policy.py'),f.with_name('window_policy.py'))
 patch(f,'    hibana_feedback=defaultdict(HibanaFeedback)',"""    from window_policy import Policy, METHODS as window_methods
    windows={}
    window_pending={}
    hibana_feedback=defaultdict(HibanaFeedback)""")
 patch(f,'split=not (method.startswith("fixed") or method=="hibana")','split=not (method.startswith("fixed") or method=="hibana" or method in window_methods)')
 patch(f,'        elif method=="hibana":',"""        elif method in window_methods:
            if req.rid not in windows:
                windows[req.rid]=Policy(method)
            controller=windows[req.rid]
            item=window_pending.pop(req.rid,None)
            if item is not None:
                last_k,accepted_gpu,t_begin,cached=item
                if cached is None:
                    accepted_n=scalar(accepted_gpu[0])-1
                    record['feedback_read']=1
                else:
                    accepted_n=cached
                # Start-to-start with any unresolved previous accept read.
                # No new GPU work has been submitted for this draft.
                dt=perf_counter_ns()-t_begin
                controller.observe(last_k,accepted_n,dt)
                record['observed']=[last_k,accepted_n,dt]
            else:
                assert controller.t==0
                record['observed']=None
            record['decision_start_ns']=perf_counter_ns()
            dep=controller.pick()
            record['policy_ns']=perf_counter_ns()-record.pop('decision_start_ns')
            record['decisions'].append(0)
            record['actions'].append(dep)
        elif method=="hibana":""")
 patch(f,'            if method=="hibana" or (method=="dv"',"""            if method in window_methods:
                window_pending[req.rid]=(used,out.accept_lens,window_start,None)
            if method=="hibana" or (method=="dv" """.rstrip())
 patch(f,'            dep=controller.pick()',"""            # Do not double charge a feedback read to two controller rewards.
            window_start=dt+t_begin if item is not None else start
            dep=controller.pick()""")
 patch(f,'            last=previous.get(rid)',"""            pending=window_pending.get(rid)
            if pending is not None and pending[1] is out.accept_lens:
                window_pending[rid]=pending[:3]+(int(accepted),)
            last=previous.get(rid)""")
 patch(f,'            hibana_feedback.pop(rid,None)',"""            windows.pop(rid,None)
            window_pending.pop(rid,None)
            hibana_feedback.pop(rid,None)""")
 patch(f,"if method!='ar' and method not in cfg['methods'][g]:continue",
         "if method not in ('ar','owo','ucbspec','ucb4') and method not in cfg['methods'][g]:continue")
 compile(f.read_text(),str(f),'exec')

