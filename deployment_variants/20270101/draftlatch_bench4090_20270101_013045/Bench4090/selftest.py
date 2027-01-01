"""No GPU and no downloads. Synthetic inputs stay in memory."""
import suite as s
from collections import Counter
def main():
    import numpy as np
    import worker as w, controller104 as c, report
    s.need(__debug__, 'assertions required')
    for f in list(s.HERE.glob('*.py'))+list((s.HERE/'panel').glob('*.py')):compile(f.read_bytes(),str(f),'exec')
    s.check()
    seen=set()
    for ph,n in s.STAGES.items():
        raw=[];jobs=[]
        for g,m in s.CARDS.items():
            js=s.schedule(ph,g)
            assert len(js)==n//2
            jobs.extend(js)
            plans=list(w.plans(js,{m:{'speed8':'helper'}}))
            assert len(plans)==2
            assert plans[1][2]==plans[0][1] and plans[1][5]['route']=={s.DL:[s.DL,'0.40']}
            for r in js:
                assert r['job_id'] not in seen;seen.add(r['job_id'])
                is_dl=r['arm']==s.DL
                is_ar=r['arm']=='ar'
                v=dict(r,run_tag='test',uuid=g,ids_equal='1',audit_ok='1',input_sha256='i',output_sha256='o',
                       input_tokens='15',output_tokens='11',decode_tokens='10',stop='stop',rounds='10',proposed='20' if is_dl else '10',
                       calls='10',accepted='0',depth_hist=('0 10' if is_dl else '10 0')+' 0'*13,
                       seconds='3' if is_ar else '1.5' if is_dl else '1.6',decode_seconds='2' if is_ar else '1' if is_dl else '1.1')
                raw.append(v)
        site={'devices':['0','1']}
        s.audit(jobs,raw,site,'test')
        for bad in [raw[:-1],raw[:-1]+[dict(raw[-1],output_sha256='bad')],raw[:-1]+[dict(raw[-1],seconds='nan')]]:
            try:s.audit(jobs,bad,site,'test')
            except (ValueError, KeyError):pass
            else:raise RuntimeError('bad data accepted')
        if ph!='00_qual':
            parts=report.analyze(raw,ph,100)
            assert len(parts['effects'])==16 and len(parts['pairs'])==n//3
            for e in parts['effects']:
                ratio=10 if e['metric']=='decode' else 100*(1.6/1.5-1)
                for k in ('gain_pct','lo95','hi95'):assert abs(e[k]-ratio)<1e-7
    assert len(seen)==2148
    for arm in (s.DL,s.SV):
        for k in range(2 if arm==s.DL else 1,16):
            t=k-int(arm==s.DL)
            n=min(t,13 if arm==s.DL else 14)
            ms=list(range(1,n+1))
            z=dict(before=1,after=2,accepted=0,k=k,decisions=ms,actions=[-1]*(n-1)+[k] if arm==s.SV else [-1]*(k-2)+[k],
                method=arm,group='speed8',graph=True,verify_width=k+1,bursts=[1]*(k-1),draft_graph_steps=k-1,wall_ns=20,sync_ns=0)
            x=dict(rounds=1,verify_count=1,non_emitting_rounds=0,accepted=0,proposed=k,decisions=n,draft_steps=k-1,graph_steps=k-1,group='speed8',ids=[1,2],output_tokens=2)
            w.trajectories(dict(actual_arm=arm,model='9B',unit='probe'),x,[z],False)
    assert c.answer(1,np.float32(.4),'0.40')==2 and c.answer(13,.7,'0.40')==-1 and c.answer(14,.3,'0.40')==15
    print('CPU PASS | two cards | 24 probes + 708 pilot + 1416 holdout | balanced pairs, bad records rejected, intervals checked. No GPU timing.')
if __name__=='__main__':main()
