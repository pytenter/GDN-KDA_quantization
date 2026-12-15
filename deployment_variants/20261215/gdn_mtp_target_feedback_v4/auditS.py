"""Read-only admission of executed decode jobs, with one closure receipt per run."""
from prepare import read,file_hash,ids_hash,DATASETS
from plan import write
from pathlib import Path
import csv,os,sys,math
from collections import Counter
def audit(tag,task=None,full=True):
    root=Path('results')/tag
    assert (Path('ops')/(tag+'.exit')).read_text().strip()=='0',tag
    r=read(root/'complete.json')
    assert r['passed']
    m=read(root/'manifest.json');s=m['suite']
    ctl=read(root/'controller.json');assert file_hash(root/'controller.json')==m['controller']
    dev={x[1].strip():int(x[0]) for x in list(csv.reader(open('ops/hardware.csv')))[1:]}[m['gpu_uuid']]
    assert m['gpu']=='NVIDIA GeForce RTX 4090' and m['seed']==1 and m['natural_stop'] and m['ring']==32
    assert m['kmax']==15 and ('--disable-radix-cache' in m['argv'])
    p=read(root/'physical.json')
    assert p['ring_length']==32 and p['state_kv_dtype']=='torch.bfloat16' and p['buffers']['temporal']['dtype']=='torch.float32'
    assert p['buffers']['temporal']['shape'][0]==24 and not p['snapshot']
    if s!='ar':
        assert p['shared_mtp_weights']==['torch.bfloat16']*2
        a=read(root/'graphs.json');b=read(root/'target-path.json')
        assert a['target_widths']==a['draft_extend_widths']==list(range(2,17))
        assert b['split_count']==a['target_split_count']==a['draft_extend_split_count']==32 and a['real_and_graph_batch']==1
    if s=='qualify':
        assert read(root/'native-vs-segmented.json')['passed'] and read(root/'action-parity.json')['passed']
    if task:
        desc=read(Path(os.environ.get('PANEL_TASKS','panel2/tasks.json')))[task];meta=read(Path('panel2/metadata.json'))
        assert m['schedule']==task and dev==desc['device'] and m['repeats']==[desc['rep']]
        assert set(c['key'] for c in m['cases'])==set(desc['keys'])
        for c in m['cases']:
            assert c['input_sha256']==meta[c['key']]['sha']
            assert meta[c['key']]['role']==desc['mode']
        for g in DATASETS:assert m['per_group'][g]==(['ar'] if s=='ar' else ctl['methods'][g])
        assert m['cap']==4096
    expect={f"early:{c['group']}:{c['key']}:{kind}:{rep}":c['input_sha256'] for c in m['cases'] for kind in m['per_group'][c['group']] for rep in m['repeats']}
    assert len(expect)==r['requests'] and set(expect)=={x.stem for x in (root/'requests').glob('*.json')}
    checks=Counter();depth=Counter();stops=Counter();matrix={};timings=0.
    for rid,h in sorted(expect.items()):
        fn=root/'requests'/(rid+'.json')
        v=read(fn)
        assert v['rid']==rid and v['input_sha256']==h and v['output_sha256']==ids_hash(v['ids'])
        assert len(v['ids'])==v['output_tokens'] and 0<v['first_tokens']<=len(v['ids'])<=m['cap']
        assert v['decode_tokens']==len(v['ids'])-v['first_tokens'] and v['decode_seconds']>0 and v['ttft']>0 and abs(v['decode_seconds']+v['ttft']-v['seconds'])<1e-5
        end=v['finish']['type'];assert end=='stop' or (end=='length' and len(v['ids'])==m['cap'])
        stops[end]+=1;timings+=v['seconds']
        matrix[rid]=file_hash(fn)
        if s=='ar':continue
        raw=root/'rounds'/(rid+'.json')
        assert v['rounds_sha256']==file_hash(raw) and v['graph_steps']==v['draft_steps']
        rr=read(raw);assert len(rr)==v['rounds'] and v['non_emitting_rounds']>=0
        cursor=1
        for j,z in enumerate(rr):
            k=z['k'];n=z['after']-z['before']
            assert z['before']==cursor and 1<=n<=k+1 and 0<=z['accepted']<=k and z['verify_width']==k+1 and 1<=k<=15
            assert z['draft_graph_steps']==k-1 and z['rid']==rid
            if z['actions']:
                assert z['actions'][-1]==k and len(z['decisions'])==len(z['actions'])
                for a,b,c in zip(z['decisions'],z['actions'][:-1],z['decisions'][1:]):assert a-b==c and b<0
            if v['method'].startswith('fixed'):assert k==int(v['method'][5:])
            if v['method'] in ('a1','a2','v2'):assert k>=dict(a1=2,a2=1,v2=3)[v['method']]
            if v['method'] in ctl.get('joint',{}).get(v['group'],{}):
                assert z['decisions']==list(range(1,min(14,k)+1)) and z['actions'][:-1]==[-1]*(min(14,k)-1)
            if s=='qualify':
                if z['ring_before'][2]:checks['flush'+str(k)]+=1
                if k<3:
                    checks['k'+str(k)+'-accept'+str(z['accepted'])]+=1
                assert z['raw_emitted'][:n]==v['ids'][cursor:cursor+n],(rid,j,n)
            cursor=z['after'];depth[str(k)]+=1
        assert cursor==len(v['ids'])
    proof=dict(tag=tag,passed=True,device=dev,requests=len(expect),seconds=timings,stops=stops,depth=depth,coverage=checks,manifest=file_hash(root/'manifest.json'),controller=m['controller'],receipts=matrix)
    name=root/'verified.json'
    if name.exists():assert read(name)==proof
    else:write(name,proof)
    print('ADMITTED',tag,dev,len(expect),round(timings,1),stops,checks,flush=True)
    return proof
if __name__=='__main__':audit(*sys.argv[1:])
