"""Synthetic checks only. No model, network, timing or dataset text."""
import suite as s, math, tempfile
from pathlib import Path
import itertools
def samples(phase,choices):
    import worker
    jobs=[];records=[]
    for g,m in s.CARDS.items():
        q=s.schedule(phase,g,choices)
        p=list(worker.plans(q,{m:{'speed8':'helper'}}))
        assert len(p)==2 and p[0][1]==p[1][2]
        assert len(p[1][5]['jobs'])==len(p[1][5]['meta'])
        assert p[1][5]['route']==({} if phase=='01_dev' else {s.DL:[s.DL,'0.40']})
        jobs+=q
        for j in q:
            a=j['actual_arm'];ar=a=='ar'
            k=int(a[5:]) if a.startswith('fixed') else 2
            depth=2+int(g)+2*int(j['dataset']=='AH')
            t=2.3 if ar else (1+(k-depth)**2*.02 if a.startswith('fixed') else .92 if a==s.DL else 1.1)
            if phase=='02_holdout' and m=='4B' and j['dataset']=='AH' and a==s.DL:t=1.04
            hist=['0']*15;hist[k-1]='5'
            records.append(dict(j,uuid=g,run_tag='test',audit_ok='1',ids_equal='1',input_sha256='input',output_sha256='output',input_tokens='12',output_tokens='11',decode_tokens='10',seconds=str(t+.1),decode_seconds=str(t),rounds='' if ar else '5',calls='0',stop='stop',depth_hist=' '.join(hist),accepted='5',proposed=str(5*k)))
    return jobs,records
def rejected(fn):
    try:fn()
    except (AssertionError,KeyError,TypeError,ValueError):return
    raise AssertionError('corrupted input passed')
def traces():
    import worker
    for a in s.FIXES+s.OTHER:
        k=int(a[5:]) if a in s.FIXES else 1 if a=='ucbspec' else 2
        if a in s.FIXES:ms,actions=[],[]
        elif a in ('owo','ucbspec'):ms,actions=[0],[k]
        elif a=='specpp':ms,actions=[2],[2]
        elif a==s.DL:ms,actions=[1],[2]
        else:ms,actions=[1,2],[-1,2]
        z=dict(k=k,actions=actions,decisions=ms,accepted=0,before=1,after=2,bursts=[k-1],draft_graph_steps=k-1,group='speed8',
            wall_ns=20000,sync_ns=200,method=a,graph=True,verify_width=k+1,observed=None,policy_ns=2,ring_before=[0,0,0],
            ring_after=[1,0,int(1+2*(k+1)>32)],verify_positions=list(range(5,5+k+1)),candidates=[1]+[8]*k,
            raw_emitted=[9],argmax=[9]*k,checked_actions=list(map(list,zip(ms,actions))),spec_audit=[[2,0,0,.1,.1,True]],
            gamma=.6,smooth=None,dv_audit=[.8,.4])
        x=dict(group='speed8',rounds=1,verify_count=1,non_emitting_rounds=0,accepted=0,proposed=k,decisions=len(ms),
               draft_steps=k-1,graph_steps=k-1,ids=[1,9],output_tokens=2,input_tokens=5)
        j=dict(actual_arm=a,unit='probe',model='9B')
        h,_=worker.trajectories(j,x,[z],True)
        assert int(h.split()[k-1])==1
        rejected(lambda:worker.trajectories(j,x,[dict(z,verify_width=0)],True))

def main():
    traces()
    import window_policy,tracecheck,controller104 as c,report
    assert __debug__
    for f in list(s.HERE.glob('*.py'))+list((s.HERE/'panel').glob('*.py')):compile(f.read_bytes(),str(f),'exec')
    assert c.answer(1,.4,'0.40')==2 and c.answer(1,.41,'0.40')==-1 and c.answer(14,.3,'0.40')==15
    for a in ('owo','ucbspec'):
        p=window_policy.Policy(a);q=tracecheck.Replay(a);obs=None
        for i in range(100):
            k=p.pick();accept=i%(k+1)
            q.check(k,accept,obs);obs=[k,accept,9000000+1200000*k+5*i]
            p.observe(*obs)
    site=dict(devices=['0','1'])
    choices=None;seen=set()
    for ph,n in s.STAGES.items():
        jobs,rows=samples(ph,choices)
        assert len(jobs)==len(rows)==n
        for j in jobs:
            assert j['job_id'] not in seen;seen.add(j['job_id'])
        s.audit(jobs,rows,site,'test')
        for bad in [rows[:-1],rows[:-1]+[dict(rows[-1],output_sha256='bad')],rows[:-1]+[dict(rows[-1],seconds='nan')]]:
            rejected(lambda:s.audit(jobs,bad,site,'test'))
        if ph=='01_dev':
            choices,grid=s.select(rows)
            assert choices=={'9B/RB':2,'9B/AH':4,'4B/RB':3,'4B/AH':5}
            assert len(grid)==60 and sum(r['selected'] for r in grid)==4
            tie,_=s.select([dict(x,decode_seconds='1') for x in rows]);assert set(tie.values())=={1}
            rejected(lambda:s.select(rows[:-1]))
    out=report.analyze(rows,choices,150)
    primary=[v for v in out['effects'] if v['clock']=='decode' and v['control']==s.BEST and v['dataset']!='GM']
    assert len(primary)==4 and sum(z['gain_pct']<0 for z in primary)==1
    assert all(z['lo_family4']<=z['lo95']<=z['hi95']<=z['hi_family4'] for z in primary)
    report.summary(out,choices,grid)
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/'file';s.write(f,b'x');s.write(f,b'x');rejected(lambda:s.write(f,b'y'))
    print('CPU PASS | 2 GPU plans | 176 qual + 2560 dev + 2560 holdout | 4 locks | 8 arms | negative case retained | no GPU timing.')
if __name__=='__main__':main()
