"""Prepare a deterministic parallel schedule from existing frozen experiment files."""
from pathlib import Path
from hashlib import sha256
import os, subprocess as sp, sys, json, collections
from datetime import datetime,timezone

u=Path(__file__).resolve().parent
d=u.parent
assert not (u/'plan.json').exists()
sp.run(['sha256sum','-c','--quiet','ops/frozen.sha256'],cwd=d,check=True)
def read(f):return json.loads(f.read_bytes())
def digest(f):return sha256(f.read_bytes()).hexdigest()
def save(f,x):
    with f.open('x') as h:json.dump(x,h,ensure_ascii=False,indent=2)
devices={}
for line in sp.check_output(['nvidia-smi','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).splitlines():
    i,n,v=line.split(', ')
    if i in ['0','1']:
        assert n=='NVIDIA GeForce RTX 4090'
        devices[i]=v
assert len(set(devices.values()))==2
assert not any(d.glob('results/online-*-r*')) and not any(d.glob('results/ar-*-r*'))
assert all(devices['1']==read(d/f'results/qualify-{cap}/manifest.json')['gpu_uuid'] for cap in (7,15))
for cap in (7,15):
    assert read(d/f'results/qualify-{cap}/complete.json')['passed']
    assert read(d/f'results/qualify-{cap}/manifest.json')['controller']==digest(d/f'fit/k{cap}/controller.json')
panel=read(d/'panel/new-test.json')['prompts']
assert len(panel)==len({c['key'] for c in panel})==len({c['prompt_id'] for c in panel})==128
g0=set()
for g in ['speed8','speed32']:
    keys=sorted([p['key'] for p in panel if p['group']==g],key=lambda k:sha256(('dual-r2-20261214:'+k).encode()).hexdigest())
    assert len(keys)==64
    g0.update(keys[:24])
def owner(rep,key):
    return '1' if rep==0 else ('0' if rep==1 or key in g0 else '1')
parts={}
unique=set()
assign=collections.Counter()
sys.path[:0]=[str(u/'next'),str(d/'source')]
from online_extended import methods_for
for rep,order in enumerate(((7,0,15),(15,7,0),(0,15,7))):
    for lane in order:
        cap=lane or 7
        suite='online' if lane else 'ar'
        ctrl=read(d/f'fit/k{cap}/controller.json')
        groups={g:methods_for(ctrl['groups'][g],cap) if lane else ['ar'] for g in ['speed8','speed32']}
        for i in ['0','1']:
            keys=[c for c in panel if owner(rep,c['key'])==i]
            if not keys:continue
            name=f'{suite}-{cap}-r{rep}'+(f'-gpu{i}' if rep==2 else '')
            total=0
            for c in keys:
                for m in groups[c['group']]:
                    k=(lane,rep,c['key'],m)
                    assert k not in unique
                    unique.add(k);assign[i]+=1;total+=1
            assert name not in parts
            parts[name]=dict(gpu=i,rep=rep,cap=cap,suite=suite,keys=[c['key'] for c in keys],requests=total,methods=groups)
assert len(unique)==9408 and assign=={'0':4312,'1':5096}
assert len(parts)==12
meta=dict(devices=devices,ports={'0':35796,'1':34796},total=len(unique),counts=dict(assign),parts=parts,
          original_freeze=digest(d/'ops/frozen.sha256'),start=datetime.now(timezone.utc).isoformat(),
          panel_sha256=digest(d/'panel/new-test.json'),r2_split='lowest 24 hashes per group SHA256(dual-r2-20261214:+key) on GPU0',
          active_start=len(list((d/'results/online-7-r0/requests').glob('*.json'))))
save(u/'plan.json',meta)
print('counts',dict(assign), 'current',meta['active_start'])
for k,x in parts.items():print(k,x['gpu'],len(x['keys']),x['requests'])
