"""Bind each bundle to exactly one GPU. No changes to the controller or measured code."""
from pathlib import Path
from prepare import read,file_hash
import sys
u=Path(__file__).resolve().parents[1]
d=u.parent
schedule=read(u/'plan.json')
def route(name):
    if name in ('qualify-7-gpu0','qualify-15-gpu0'):
        cap=int(name.split('-')[1])
        old=d/f'results/qualify-{cap}'
        parent=read(old/'manifest.json')
        r=dict(suite='qualify',gpu='0',rep=0,cap=cap,requests=read(old/'complete.json')['requests'],
               methods=parent['per_group'],keys=[z['key'] for z in parent['cases']])
    else:r=schedule['parts'][name]
    return dict(r,uuid=schedule['devices'][r['gpu']],port=schedule['ports'][r['gpu']])

def qualify_manifest(m,src,r):
    cap=r['cap']
    q=read(d/f'results/qualify-{cap}/manifest.json')
    assert all(m[f]==q[f] for f in ('gpu','model','sglang','torch','cuda','triton','hibana_feedback_sha256'))
    assert m['gpu_uuid']==r['uuid'] and m['suite']==r['suite'] and m['repeats']==[r['rep']]
    assert m['controller']==q['controller']==file_hash(d/f'fit/k{cap}/controller.json')
    assert m['kmax']==cap and m['per_group']==r['methods']
    assert {s['key'] for s in m['cases']}==set(r['keys'])
    argv=m['argv']
    original=src.resolve().parent==d/'results'
    code=(d if original else u)/'next/online_extended.py'
    assert m['code_sha256']==file_hash(code)
    assert argv[argv.index('--port')+1]==str(r['port'])
    assert m['ring']==(16 if r['suite']=='ar' else 2*(cap+1))
    expected=q['argv'].copy()
    expected[expected.index('--port')+1]=str(r['port'])
    if r['suite']!='ar':
        assert expected==argv
    else:
        assert '--speculative-algorithm' not in argv and '--enable-linear-replayssm' in argv
        for k in ['--tp-size','--model-path','--dtype','--mamba-ssm-dtype','--context-length','--random-seed','--max-running-requests','--cuda-graph-config','--attention-backend']:
            assert expected[expected.index(k)+1]==argv[argv.index(k)+1]
    if (src/'complete.json').exists():assert read(src/'complete.json')['requests']==r['requests']

if __name__=='__main__':
    i=sys.argv[1]
    if i=='check':
        for name,p in schedule['parts'].items():
            if p['gpu']=='1' and p['rep']==0:
                src=d/'results'/name
                if (src/'manifest.json').exists():qualify_manifest(read(src/'manifest.json'),src,route(name))
        print('original manifest and device binding checked')
    elif i=='id':print(schedule['devices'][sys.argv[2]])
    else:
        jobs=(['qualify-15-gpu0','qualify-7-gpu0'] if i=='0' else [])
        jobs+=[k for k,v in schedule['parts'].items() if v['gpu']==i]
        for name in jobs:
            r=route(name)
            print(name,r['suite'],r['cap'],r['rep'],r['requests'])
