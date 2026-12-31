"""CPU-only invariants. Does not create any run files or import GPU code."""
from collections import Counter
import numpy as np
from pathlib import Path
import suite as S,worker as W,controller104 as C
from staging import DATA
def main():
    S.need(__debug__,'python -O unsupported')
    for f in S.HERE.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    rows=S.check()
    import report as R,verify_points as V
    from unittest.mock import patch
    for text,allowed in [('NVIDIA GeForce RTX 4090',True),('NVIDIA GeForce RTX 4090 D',False),('NVIDIA GeForce RTX 4090D',False)]:
        with patch.object(S.subprocess,'check_output',return_value='0, '+text+', GPU-a\n1, '+text+', GPU-b\n'):
            try:detected=S.devices()
            except ValueError:assert not allowed
            else:assert allowed and detected==['GPU-a','GPU-b']
    assert len(rows)==S.STAGES['07_tau']
    fixture=[]
    def sample(x):
        factor={'0.47':1.02,'0.42':1.01,'0.49':1.005}.get(x['tau'],1.)
        scale={'A':.8,'B':1.,'C':1.2,'AR':1,'R':1.1}[x['block']]
        return dict(x,decode_seconds=scale/factor,seconds=2.,decode_tokens=10,output_tokens=11,rounds=4,proposed=12,calls=8)
    fixture=list(map(sample,rows))
    ar={x['job_id']:x for x in fixture if x['arm']=='ar'}
    scores=V.direct(fixture,S.BLOCKS,ar)
    shortlist=[t for t in V.rank(scores)if t!=S.REF][:3]
    assert shortlist==['0.47','0.42','0.49']
    assert [t for t in V.rank({k:1 for k in scores})][:4]==['0.40','0.39','0.41','0.38']
    ret=S.qualify('09_retest',rows,shortlist)
    assert len(ret)==1024 and Counter(x['tau']for x in ret)=={t:256 for t in ['0.40',*shortlist]}
    positions=Counter((x['model'],x['gpu'],x['dataset'],x['turn'],x['tau'],i%4)for i,x in enumerate(ret))
    for (*k,pos),v in positions.items():
        assert all(positions[tuple(k)+(j,)]==v for j in range(4))
    for panel,block,half in [(fixture,S.BLOCKS,S.PANEL=='fast'),(list(map(sample,ret)),{'R':['0.40',*shortlist]},False)]:
        out,err=R.compute(panel,block,ar,half,n=48)
        assert err<1e-8 and out['ranking'][0]['tau']=='0.47'
        assert abs(out['ranking'][0]['gain_pct']-2.)<1e-8
        assert abs(sum(x['bootstrap_top_pct']for x in out['ranking'])-100)<1e-7
        for key,v in [('decode_seconds',float('nan')),('decode_tokens',9)]:
            try:R.compute(panel[:-1]+[dict(panel[-1],**{key:v})],block,ar,half,10)
            except ValueError:continue
            raise AssertionError('invalid data accepted')
    assert len(C.TAUS)==25
    for i,t in enumerate(C.TAUS):
        v=np.float32(t)
        assert C.answer(1,v,t)==2 and C.answer(1,v,t,True)==1
        assert C.answer(13,np.nextafter(v,np.float32(1)),t)==-1 and C.answer(14,0,t)==15
        assert sum(C.answer(2,v,j)==-1 for j in C.TAUS)==i
    warm={m:{} for m in ['9B','4B']};choices={}
    for g in '01':
        seen=set();paths={};count=0
        for ph in ['00_qual',*S.STAGES]:
            jobs=[x for x in S.qualify(ph,rows,shortlist) if x['gpu']==g]
            for m,tag,ref,mode,cap,t,part in W.plans(jobs,warm):
                assert (m,tag) not in seen;seen.add((m,tag))
                assert len(t['jobs'])==len(t['meta'])==len(part)
                if mode!='ar':
                    choices=['0.40',*shortlist] if ph=='09_retest' else S.BLOCKS[tag[-1]]
                    assert t['route']=={'dl'+u[-2:]:['single104',u] for u in choices}
                    assert len(t['route'])==(4 if ph=='09_retest' else 9)
                for r in part:
                    j=r['job_id'];assert j not in paths
                    paths[j]=(m,tag,W.filename(r))
                    assert paths[r['ref_ar']]==(m,ref,W.filename(r,'ar'))
                    if r['mt_history']:assert r['mt_history'] in paths
                if ph!='00_qual':count+=len(part)
        assert count==S.TOTAL//2 and len(seen)==28 and len(set(paths.values()))==len(paths)
    assert len(W.qual('0'))==len(W.qual('1'))==224
    for k in range(1,16):
        for a in ('single104','stepwise','static5','latest_cf','history_cf',*sorted(C.COST)):
            if (a in C.COST and C.COST[a][1]!=k) or (a=='static5' and k!=5) or (k==1 and a!='stepwise'):continue
            n=k-1 if a!='stepwise' else min(k,14);d=n-int(k==15 and a!='stepwise')+int(a.startswith('read'))
            j=dict(actual_arm=a,tau='0.40')
            z=dict(k=k,accepted=0,after=2,before=1,decisions=list(range(1,d+1)),actions=[-1]*(n-1)+[k],method=W.method(j),group='speed8',graph=True,verify_width=k+1,bursts=[1]*(k-1),draft_graph_steps=k-1,wall_ns=1,sync_ns=0,dl_chain=[1]*(k+1))
            x=dict(rounds=1,verify_count=1,non_emitting_rounds=0,accepted=0,proposed=k,decisions=d,draft_steps=k-1,graph_steps=k-1,group='speed8',ids=[1,2])
            W.trajectories(j,x,[z],False)

    print('CPU CHECK PASS',S.PANEL,S.TOTAL,'measured,',S.TOTAL//2,'per card, plus 448 qualification requests. No GPU execution.',flush=True)
if __name__=='__main__':main()
