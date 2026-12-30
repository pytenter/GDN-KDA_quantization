"""CPU contract tests only. Does not read prompts, model weights, devices or timers."""
import os,sys,subprocess
from design import *
import numpy as np
import dl_runtime as rt,score,fit,audit
from types import SimpleNamespace
def fixtures():
    mock=[]
    for j in inventory():
        a=j['method']
        mock.append(dict(**j,arm=normal(a),decode=100,seconds=1.02 if a.startswith('read') else 1.,total=1.2,
            trajectory='TEST',proposed=100,rounds=40,verify=40,calls=50,**{k:1. for k in audit.FIELDS}))
    return mock
def test():
    assert __debug__
    for f in HERE.glob('*.py'):compile(f.read_text(),str(f),'exec')
    for f in HERE.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
    assert len(history())==4 and len(rows(HERE/'data/cost.csv'))==16
    assert sha(HERE/'data/dev.csv')=='fed000ab7256805534cccf4b7707eeee8b69044f3bdf602a00685f9e3c066fc1'
    assert (HERE/'plan.csv').read_bytes()==csvb(list(inventory()))
    assert collections.Counter((x['model'],x['gpu']) for x in inventory())=={('9B',0):1812,('4B',1):1812}
    j=list(inventory(True));assert len(j)==len({x['job_id'] for x in j})==3688
    for g,m in itertools.product((0,1),MODELS):
        items=schedule('main',g,m,False)
        for d in SPEED:
            v=[normal(x['method']) for x in items if x['dataset']==d]
            assert len(v)==256 and all(len(set(v[i::16]))==16 for i in range(16))
            assert all(len(set(v[i:i+16]))==16 for i in range(0,len(v),16))
        assert set(x['unit'] for x in panels('main',g)).isdisjoint(x['unit'] for x in panels('cost',g))
        assert panels('cost',g)==panels('profile',g)
        assert len({(x['key'],x['method'],x['rep']) for x in schedule('cost',g,m,False)})==256
    rng=np.random.default_rng(42)
    x=np.column_stack([rng.uniform(size=(240,14)),rng.integers(16,size=240)])
    aux=fit.fit(x)
    cfg=dict(live={'g':{TAU:dict(heads=aux['refit15'])}})
    assert sum(m+1 for m in range(1,14))==104 and sum(15*(m+1) for m in range(1,15))==1785
    for m in range(1,15):
        for s in x[:20,:m]:
            f=lambda a:rt.oracle(cfg,aux,'g',a,m,s)
            assert f('eq7')==f(TAU)==f('jointOLS')==f('refit15')
            assert f('raw2')==f('single104')==f('refit1')==f('joint1')
            assert f('linno')==f('jointNo')
    seg=SimpleNamespace(p_only=[SimpleNamespace(replay=lambda:None) for i in range(14)])
    dl=rt.Policy(seg,SimpleNamespace(output=lambda *x:0),{},False,'cost')
    for arm in [*rt.CAPS,*rt.ALT,'linno']+[op+str(k) for op in COST+PROF for k in KS]:
        for goal in range(2,16):
            active=dict(decisions=[],actions=[])
            def normal_choice(a,m):
                if not(m==14 and a in rt.ONLY):active['decisions'].append(m)
                if a in ('linno','jointNo'):return min(goal,15) if m>=goal or m==14 else -1
                return m+1 if m+1>=goal else -1
            dl.choose=lambda g,a,m,*args:normal_choice(a,m)
            pieces=[]
            k=dl.chain('g',arm,active,lambda s,f:f(),int,lambda g,a,lo,m:normal_choice(a,m),lambda m,b,keep:pieces.append((m,b)))
            assert pieces==[(m,m+1) for m in range(1,k)]
            if arm in rt.CAPS or arm in rt.ALT or arm=='linno':assert k==min(goal,rt.CAPS.get(arm,15))
            else:assert arm.endswith(str(k))
            row=dict(**active,k=k,accepted=0,after=2,before=1,graph=True,verify_width=k+1,bursts=[1]*(k-1),draft_graph_steps=k-1,
                     method=arm,group='g',wall_ns=100,sync_ns=1,switch_ns=1)
            rec=dict(ids=[1,2],rounds=1,group='g',verify_count=1,non_emitting_rounds=0,proposed=k,accepted=0,decisions=len(active['decisions']),draft_steps=k-1,graph_steps=k-1)
            audit.check_rounds(rec,[row],'main',arm)
    mock=fixtures()
    o=score.derive(mock,100)
    assert len(o['paired'])==64 and len(o['stages'])==16
    assert all(abs(v['all_us']-500)<1e-8 for v in o['stages'])
    assert score.render(o) and score.latex(o)
    x=mock.pop(next(i for i,v in enumerate(mock) if v['stage']=='main'))
    try:score.derive(mock,100)
    except AssertionError:pass
    else:raise AssertionError('missing job was not detected')
    print('PASS CPU rules, schedules, paired controls, critical thresholds, round paths and report tests. No GPU measurements.')
if __name__=='__main__':test()

