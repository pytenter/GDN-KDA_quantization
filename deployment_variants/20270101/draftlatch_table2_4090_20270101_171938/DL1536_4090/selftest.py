"""In-memory CPU fixtures. This module never creates device receipts or results."""
from collections import Counter
from pathlib import Path
import itertools, math, subprocess
import controller104 as ctl
import suite as S
import stats as A
import worker, report, verify

def bad(f):
    try:f()
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError('negative control failed')

def fixture(ph):
    jobs=[];meas=[]
    refs={(r['model'],r['unit']):r for r in A.rows(S.HERE/'data/reference.csv')}
    for g,m in S.CARDS.items():
        q=S.schedule(ph,g)
        ps=list(worker.plans(q,{m:{'speed8':'helper'}}))
        assert len(ps)==2 and ps[0][1]==ps[1][2] and ps[0][3]=='ar'
        assert ps[1][3]==('p1check' if ph=='00_qual' else 'm1formal')
        assert ps[1][5]['route']=={a:[a,'0.40'] for a in S.SD}
        assert all(len(p[5]['jobs'])==len(p[5]['meta'])==len(p[6]) for p in ps)
        assert set(ctl.runtime_key(*x) for x in ps[1][5]['route'].values())=={('single104','0.40'),('stepwise','0.40')}
        jobs.extend(q)
        for j in q:
            u=j['unit'];a=j['arm'];ar=a=='ar'
            cap=int(j['cap']);nt=cap if u=='probe-short' else 31
            it=refs.get((m,u),{}).get('input_tokens','4')
            sec={'ar':2.,'static5':1.2,'stepwise':1.0,'single104':.98}[a]
            if j['dataset']=='RB' and a=='single104':sec=1.16
            k={'static5':5,'stepwise':3,'single104':4,'ar':1}[a]
            h=[0]*15;h[k-1]=10
            meas.append(dict(j,uuid=g,run_tag='test',audit_ok='1',ids_equal='1',input_sha256='test',output_sha256='test',
                stop='length' if nt==cap else 'stop',input_tokens=it,output_tokens=str(nt),decode_tokens=str(nt-1),
                seconds=str(sec+.1),ttft='0.1',decode_seconds=str(sec),verifies='10',rounds='' if ar else '10',
                depth_hist='' if ar else ' '.join(map(str,h)),calls='' if ar else str(10*(k if a=='stepwise' else k-1)),
                proposed='' if ar else str(k*10),accepted='' if ar else '20'))
    S.audit(jobs,meas,dict(devices=['0','1']),'test')
    return jobs,meas

def trace():
    for a,depths in [('stepwise',(1,2,14,15)),('static5',(5,)),('single104',(2,3,14,15))]:
        for k in depths:
            n=min(14,k) if a=='stepwise' else min(13,k-1)
            l=n if a=='stepwise' else k-1
            z=dict(method=a,group='speed8',before=1,after=2,accepted=0,k=k,decisions=list(range(1,n+1)),
               actions=[-1]*(l-1)+[k],graph=True,verify_width=k+1,bursts=[1]*(k-1),draft_graph_steps=k-1,wall_ns=10,sync_ns=1)
            x=dict(rounds=1,verify_count=1,non_emitting_rounds=0,proposed=k,accepted=0,decisions=n,graph_steps=k-1,draft_steps=k-1,group='speed8',ids=[2,3])
            def run():worker.trajectories(dict(actual_arm=a),x,[z],False)
            run();z['decisions']=[0]*n;bad(run)

def main():
    assert __debug__ and ctl.answer(1,.4,'0.40')==2 and ctl.answer(1,.4,'0.40',True)==1
    assert ctl.answer(1,.41,'0.40')==-1 and ctl.answer(14,.2,'0.40')==15
    assert ctl.answer(14,.2,'0.40',True)==14 and ctl.answer(14,.91,'0.40',True)==15
    assert S.sha(S.HERE/'controller104.py')=='f5f1093d48983f195bbf1e22db2cca560bd512e62e8394e4268246facc6aa659'
    for f in [*S.HERE.glob('*.py'),*(S.HERE/'panel').glob('*.py')]:compile(f.read_bytes(),str(f),'exec')
    for f in S.HERE.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
    trace()
    class Probe:
        def __init__(self,action):self.action=action
        def read(self,key,m,active,ev,scalar):
            active['decisions'].append(m)
            return self.action(m)
    for arm in S.SD:
        for a,b in [(False,True),(True,False)]:
            active=dict(actions=[],decisions=[])
            calls=[]
            policy=Probe(lambda m:ctl.answer(m,.9 if a else .3,'0.40',arm=='stepwise'))
            k=ctl.Policy.chain(policy,arm,'0.40',active,None,None,lambda i,j,flag:calls.append((i,j,flag)))
            assert k==(5 if arm=='static5' else 15 if a else 1 if arm=='stepwise' else 2)
            assert calls==[(i,i+1,True) for i in range(1,k)]
            assert len(active['decisions'])==S.decision_counts(arm,[int(i==k) for i in range(1,16)])
    old=A.pinned(S.HERE/'data/reuse.csv',A.OLD_SHA)
    prior=A.pinned(S.HERE/'data/reference.csv',A.REF_SHA)
    jobs=A.pinned(S.HERE/'jobs.csv',A.JOBS_SHA)
    assert jobs==S.alljobs() and S.alljobs(True)==S.load(S.HERE/'qualification.csv')
    assert S.sha(S.PLAN)=='90c5de57416a5e4d7363490beac3e1263ea84b504b39fa992d5ec1ac660bd8c1'
    assert S.sha(S.HERE/'data/speed8.csv')=='a49a06ed256aae368ceb2335fd90700cac41f101b72d7091ed0d918e0e8c401c'
    assert len(set(x['job_id'] for x in jobs))==1536
    assert Counter((j['model'],j['dataset'],j['arm']) for j in jobs)=={(m,d,a):A.N[d] for m in A.MODELS for d in ('RB','AH','8K') for a in A.ARMS}
    assert {r['unit'] for r in jobs if r['dataset']=='8K'}=={'ho-speed8-%02d'%i for i in range(32)}
    assert not {r['id'] for r in S.check() if r['split']=='pilot'}&{r['unit'] for r in jobs}
    fake=[]
    for ph in S.STAGES:
        q,z=fixture(ph)
        if ph!='00_qual':fake+=z
    merged,_=A.validate(old,fake,jobs,prior)
    bad(lambda:A.validate(old,fake[:-1],jobs,prior))
    for err in [dict(ids_equal='0'),dict(calls='9999'),dict(gpu='0'),dict(ttft='90')]:
        bad(lambda:A.validate(old,fake[:-1]+[dict(fake[-1],**err)],jobs,prior))
    a=A.analyze(merged,160)
    assert len(a['table2'])==6 and len(a['by_workload'])==30
    verify.independent(merged,a['by_workload']+a['table2'])
    assert all(r['decode']<0 for r in a['by_workload'] if r['dataset']=='RB' and r['contrast']=='DL / Step')
    assert 'tab:dl_ablation' in report.latex(a['table2'])
    print('CPU checks passed. Fixed plan 1536 (768+768), probes 32, historical 2048. No GPU timing produced.',flush=True)
if __name__=='__main__':main()
