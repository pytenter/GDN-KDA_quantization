"""Gate each fork scan on verified raw per-prefix records."""
import sys,math
from pathlib import Path
from collections import Counter
from plan import write
from prepare import read,file_hash

def audit(d,complete=True):
    m=read(d/'manifest.json')
    assert m['gpu_uuid']==__import__('os').environ['MOTIVATION_GPU']
    p=read(d/'physical.json');g=read(d/'graphs.json')
    assert p['buffers']['temporal']['dtype']=='torch.float32' and p['ring_length']==m['ring']==g['ring']
    assert p['periodic_replay'] and not p['snapshot'] and p['state_kv_dtype']=='torch.bfloat16'
    ks=m['depths']
    assert ks==list(range(1,m['ring']//2))
    assert g['target_widths']==g['draft_extend_widths']==[k+1 for k in ks]
    assert g['target_split_count']==g['draft_extend_split_count']==32 and g['real_and_graph_batch']==1
    cases=read(d/'plan.json')
    if complete:
        assert read(d/'complete.json')==dict(passed=True,prompts=len(cases),ring=m['ring'])
        assert len(list((d/'receipts').glob('*.json')))==len(cases)
    n=Counter(); dropped=Counter();seen=set()
    for case in cases:
        fn=case['key']+'.json'
        if not complete and not (d/'receipts'/fn).exists():continue
        r=read(d/'receipts'/fn)
        assert r['prefix_sha256']==file_hash(d/'prefixes'/fn)
        assert r['teacher_sha256']==file_hash(d/'teacher-overrides'/fn)
        frames=read(d/'prefixes'/fn)
        assert len(frames)==r['compared']==len(case['samples'])
        n['interventions']+=r['teacher_changes']
        for f,x in zip(frames,case['samples'],strict=True):
            assert f['hash']==x['prefix_sha256'] and f['hash'] not in seen and f['position']==x['position']
            seen.add(f['hash']);n[case['group']]+=1
            z=f['rows']
            assert len(f['metrics'])==max(ks) and all(math.isfinite(s) for a in f['metrics'] for s in a)
            assert len(z)==3*len(ks) and {(v['k'],v['repeat']) for v in z}=={(k,t) for k in ks for t in range(3)}
            by={v['k']:v for v in z if not v['repeat']}
            for v in z:
                k=v['k']
                assert v['graph_width']==len(v['candidates'])==k+1
                assert set(v['graphs'])==({'target','extend','draft'} if k>1 else {'target','extend'})
                assert all(b==[1,1] for b in v['graphs'].values())
                assert v['wall_ns']>0 and v['gpu_ms']>0 and v['candidates'][0]==x['anchor']
                assert v['raw_output'][:-1]==v['candidates'][1:v['accepted']+1]
                if m.get('profile'):assert len(v['stages_ms']['gdn_layers'])==24
                n['rounds']+=1
            reasons=dict(unstable=any(v['raw_output']!=by[v['k']]['raw_output'] or v['candidates']!=by[v['k']]['candidates'] for v in z),
                nonnested=any(v['candidates']!=by[max(ks)]['candidates'][:v['k']+1] for v in z),
                disagreed=any(v['reference_raw_output']!=v['raw_output'] for v in z),
                nonmonotone=any(by[k]['accepted']<by[k-1]['accepted'] for k in ks[1:]),
                eos=any(any(t in (248044,248046) for t in v['raw_output']) for v in z))
            if any(reasons.values()):dropped.update(k for k,v in reasons.items() if v)
            else:n['strict_'+case['group']]+=1
    assert n['rounds']==len(seen)*3*len(ks)
    if complete:assert min(n['strict_'+g] for g in ('speed8','speed32'))>=1
    return dict(counts=dict(n),exceptions=dict(dropped),finished=complete)
if __name__=='__main__':
    path=Path(sys.argv[1])
    print(audit(path,'--partial' not in sys.argv))
