"""Shanghai only: recover the two pre-inference cache-pool rejections.
No change to the worker or the formal protocol. Preserve all original FAIL events."""
import json,sys,os
from pathlib import Path
home=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(home/'src'))
import gate,queue_d as q
assert __debug__ and q.SITE=='sh' and Path(os.environ['D_HOME']).resolve()==home
assert q.sha(home/'src/queue_d.py')=='129e8d1f91c53960e1cf24ccff29c0911c7e6fee7c3f9980b36d76c1c00c2313'
profile='c3520f482271407dd6f281f4a2b796ae360fc8f5b663ef7e85ed9c652ff4bfb5'
assert q.sha(q.OPS/'protocol.json')==profile
base_classify,base_run=q.classify,q.run
def reviewed(log):
    kind=base_classify(log)
    if kind!='implementation_error':return kind
    p=log.parent
    if not (p/'phase.json').exists() or q.read(p/'phase.json')['step']!='engine_load_pool_and_capture':return kind
    if (p/'done.json').exists() or list(p.glob('*diverg*')):return kind
    t=log.read_text(errors='replace')[-30000:]
    if not all(s in t for s in ('kv_cache_configurator.py','in _profile_available_bytes','ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.94.')):return kind
    if any(s in t for s in ('CUDA error:', 'illegal memory access','AR divergence','AssertionError','RuntimeError:')):return kind
    return 'capacity'
def resume():
    assert os.environ.get('D_GO')=='validated'
    events=[json.loads(line) for line in (q.OPS/'events.jsonl').read_text().splitlines()]
    pending=[]
    for i,uid in enumerate(['1798340669624768228','1798340814965869912']):
        name=f'9B-B4-G{i}-Stau-qual-r0-{uid}'
        e,=[x for x in events if x['step']=='FAIL' and x['attempt']==name]
        p=home/'private'/name
        args=q.read(p/'args.json')
        assert args==dict(protocol=profile,backend='S',gpu=i,model='9B',k='tau',stages=[['qual',0]],batch=4)
        assert all(e[k]==v for k,v in args.items())
        assert e['kind']=='implementation_error' and e['exit']==137 and e['phase']=='engine_load_pool_and_capture'
        assert not (q.rawkey('9B',4,i,'qual','S','tau',0)/'ok.json').exists()
        l=p/'private.log'
        assert reviewed(l)=='capacity'
        pending.append((q.failure('9B',4,i,'S','tau'),dict(**args,attempt=name,kind='capacity',phase=e['phase'],exit=e['exit'],original_kind=e['kind'],log_sha256=q.sha(l))))
    q.receipt(q.OPS/'capacity-review.json',dict(adapter=q.sha(__file__),original_fail_preserved=True,exclusions=[x for _,x in pending]))
    for dst,obj in pending:
        if not dst.exists():
            q.receipt(dst,obj)
            q.event('CAPACITY_REVIEW',**obj)
        else:assert q.read(dst)==obj
    print('Two failed B=4 Stau qualifications confirmed as cache pool refusals. Original queue resuming.',flush=True)
    return base_run()
if __name__=='__main__':
    q.run=resume
    q.classify=reviewed
    gate.main()

