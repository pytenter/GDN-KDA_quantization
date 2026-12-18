from collect_build import *
def paper(d,c):
 src=d/'src'
 f=src/'online3.py'
 shutil.copyfile(N/'paper.py',src/'paper.py')
 meta=read(B/'trained/summary.json')['selected']
 assert meta['sha256']==hashfile(d/'selected.pt') if (d/'selected.pt').exists() else True
 c['paper']=meta
 patch(src/'dispatch3.py',"if kind.startswith('fixed'):continue","if kind.startswith('fixed') or kind in ('dv','specpp'):continue")
 patch(f,"    previous={}","""    previous={}
    from paper import Predictor,update,dv_step
    dv_history={}
    spec=None
    alpha=config['paper']['alpha']""")
 patch(f,"        nonlocal segments,rules","        nonlocal segments,rules,spec")
 patch(f,'        rules.warm()',"""        rules.warm()
        spec=Predictor.load(config['paper'],segments,Path(os.environ['ABL_PANEL']))""")
 patch(f,"        small=(kind.startswith",'''        if kind=='specpp':
            # d1 is already available. Its classifier is evaluated only after d2 is proposed.
            if m==1:
                if replay.get('type') not in ('segment','empty'):spec.acc.fill_(1.)
                return -1
            active["decisions"].append(m)
            if replay.get('type')=='empty':scalar(segments.tokens[0,0])
            if replay.get('type') not in ('segment','empty'):
                ev('predict',spec.graph.replay)
            if replay.get('type') in ('device','empty','segment'):return replay['moves'][m]
            stop=scalar(spec.stop)
            if mode=='qualify':
                p=spec.model(segments.carry).softmax(-1)[0,1]
                assert torch.allclose(p,spec.prob,atol=1e-6)
                active.setdefault('spec_audit',[]).append([m,int(segments.tokens[0,m-2]),int(segments.tokens[0,m-1]),float(p),float(spec.acc),stop])
            return m if stop else (15 if m==14 else -1)
        if kind=='dv':
            active["decisions"].append(m)
            if replay.get('type')=='empty':scalar(segments.tokens[0,0])
            if replay.get('type') not in ('segment','empty'):
                ev('feature',segments.p_only[m-1].replay)
            if replay.get('type') in ('device','empty','segment'):return replay['moves'][m]
            t=perf_counter_ns()
            p=segments.values[0,m-1,0].item()
            active["sync_ns"]+=perf_counter_ns()-t
            if mode=='qualify':
                torch.testing.assert_close(segments.logits[m-1].softmax(-1).max(),segments.values[0,m-1,0],rtol=4e-5,atol=3e-5)
                active.setdefault('dv_audit',[]).append(p)
            return dv_step(p,active["gamma"],m)
        small=(kind.startswith''')
 # At m=1 SpecDec++ always continues. Do not invent a read or a segment there.
 patch(f,'                active["actions"].append(answer)','                if method!="specpp" or m!=1:active["actions"].append(answer)')
 patch(f,'        dep=maximum','''        if method=="dv":
            if 'fork_dv' in control:
                hist=control['fork_dv']
            else:
                hist=dv_history.get(req.rid,(.6,None))
                if req.rid in previous:
                    oldk,accepted=previous.pop(req.rid)
                    hist=update(hist,scalar(accepted[0])-1,oldk,alpha)
                    dv_history[req.rid]=hist
                    record['feedback_read']=1
            record.update(gamma=hist[0],smooth=hist[1])
        dep=maximum''')
 patch(f,'            if method=="hibana":\n                previous[req.rid]', '            if method=="hibana" or (method=="dv" and "fork_dv" not in control):\n                previous[req.rid]')
 patch(f,'            if log["method"]=="hibana"','''            if log["method"]=="dv" and last is not None and last[1] is out.accept_lens:
                previous.pop(rid)
                dv_history[rid]=update(dv_history.get(rid,(.6,None)),accepted,last[0],alpha)
            if log["method"]=="hibana"''')
 patch(f,'            hibana_feedback.pop(rid,None)','            dv_history.pop(rid,None)\n            hibana_feedback.pop(rid,None)')
 f=src/'fork_live.py'
 patch(f,"    issued={};counts={}","    from paper import update\n    issued={};counts={};history={}")
 patch(f,'                def branch(method,','''                doc['dv_state']=history.get(rid,(.6,None))
                def branch(method,''')
 patch(f,'                    control[\'apply\'](worker,15);snap.restore()',"""                    control['apply'](worker,15);snap.restore()
                    if method=='dv':control['fork_dv']=doc['dv_state']""")
 patch(f,'                    control[\'events\']=False;',"""                    control.pop('fork_dv',None)
                    control['events']=False;""")
 patch(f,'        n=int(result.accept_lens[0]);tok.extend','''        n=int(result.accept_lens[0])
        history[rid]=update(history.get(rid,(.6,None)),n-1,result.early_record['k'],cfg['paper']['alpha'])
        tok.extend''')
 f.write_text(f.read_text().replace("cfg['pilot_main']","methods"))
