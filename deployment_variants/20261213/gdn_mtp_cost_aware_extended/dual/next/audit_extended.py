"""Verify prior and new natural online requests. No replayed or partial cases scored."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,sys
from prepare import file_hash,ids_hash,read
from plan import write
from scan_analysis import csvout
from summarize_online import registry,aggregate,pairing,paired_stat

def stage(root,src):
    m=read(src/'manifest.json')
    summary=read(src/'complete.json')
    assert summary['passed'] and summary['suite']==m['suite']
    from dualbind import route, qualify_manifest
    routing=route(src.name)
    qualify_manifest(m,src,routing)
    assert m['gpu_uuid']==routing['uuid']
    assert m['natural_stop'] and m['seed']==1
    assert m['controller']==file_hash(src/'controller.json')
    p=read(src/'physical.json')
    assert not p['snapshot'] and p['state_kv_dtype']=='torch.bfloat16' and p['buffers']['temporal']['dtype']=='torch.float32'
    assert p['ring_length']==m['ring']
    if m['suite']!='ar':
        gr=read(src/'graphs.json')
        assert gr['target_split_count']==gr['draft_extend_split_count']==32 and gr['real_and_graph_batch']==1
        if 'kmax' in m:
            assert p['periodic_replay'] and gr['ring']==m['ring']
            assert gr['target_widths']==gr['draft_extend_widths']==list(range(4,m['kmax']+2))
    if m['suite']=='qualify':
        assert read(src/'native-vs-segmented.json')['passed'] and read(src/'action-parity.json')['passed']
    todo={(c['group'],c['key'],rep,method):c['input_sha256'] for c in m['cases'] for rep in m['repeats']
          for method in m.get('per_group',{}).get(c['group'],m['methods'])}
    assert len(todo)==summary['requests']
    if m['suite'] in ['online','ar'] and 'kmax' in m:
        ctrl=root/'fit'/('k'+str(m['kmax']))/'controller.json'
        assert m['controller']==file_hash(ctrl)
        assert m['cap']==4096
        panel=[c for c in read(root/'panel/new-test.json')['prompts'] if c['key'] in routing['keys']]
        assert len(panel)==len(m['cases'])==len(routing['keys'])
        assert {(x['key'],x['input_sha256']) for x in panel}=={(x['key'],x['input_sha256']) for x in m['cases']}
    rows={}
    for f in (src/'requests').glob('*.json'):
        r=read(f)
        key=(r['group'],r['key'],r['repeat'],r['method'])
        assert key not in rows and todo[key]==r['input_sha256']
        assert len(r['ids'])==r['output_tokens'] and ids_hash(r['ids'])==r['output_sha256']
        assert r['finish']['type'] in ('stop','length') and 0<r['output_tokens']<=m['cap']
        if r['finish']['type']=='length':assert r['output_tokens']==m['cap']
        assert r['ttft']>0 and r['seconds']>=r['ttft']
        assert abs(r['decode_seconds']+r['ttft']-r['seconds'])<1e-7
        assert r['first_tokens']>0 and r['decode_tokens']==r['output_tokens']-r['first_tokens']
        r['decode_tok_s']=r['decode_tokens']/r['decode_seconds'] if r['decode_tokens'] else None
        r['allocator_peak_gib']=r['torch_allocator'][0]/2**30 if r.get('torch_allocator') else None
        r['panel']='fresh';r['archive']=src.name
        if r['method']!='ar':
            raw=src/'rounds'/f"{r['rid']}.json"
            assert file_hash(raw)==r['rounds_sha256']
            steps=read(raw);M=m.get('kmax',7)
            assert len(steps)==r['rounds']<=r['verify_count']
            cursor=1
            for a in steps:
                assert cursor==a['before']<a['after']<=cursor+a['k']+1
                assert a['verify_width']==a['k']+1 and 3<=a['k']<=M and 0<=a['accepted']<=a['k']
                if 'kmax' in m:
                    assert a['k']-1==a['draft_graph_steps']==sum(a['bursts'])
                    if a['actions']:
                        assert len(a['actions'])==len(a['decisions'])
                        assert a['actions'][-1]==a['k']
                        assert all(v<0 and b==c-v for c,v,b in zip(a['decisions'],a['actions'],a['decisions'][1:]))
                cursor=a['after']
            assert cursor==r['output_tokens'] and sum(a['k'] for a in steps)==r['proposed']
            assert sum(a['accepted'] for a in steps)==r['accepted']
            r.update(round_tokens=cursor-1,round_wall_s=sum(a['wall_ns'] for a in steps)*1e-9,
                     graph_rounds=sum(a['draft_graph_steps']==a['k']-1 for a in steps),
                     round_shape_sha256=ids_hash([a[b] for a in steps for b in ('before','after','k','accepted')]))
        r['gpu_index']=routing['gpu']
        r['gpu_uuid']=m['gpu_uuid']
        rows[key]=r
    assert rows.keys()==todo.keys()
    return rows

def summary(records,out,label):
    out.mkdir(parents=True,exist_ok=True)
    grouped=defaultdict(list);aggregates=[];pairs=[];comp=[]
    for key in sorted(records):
        z=records[key]
        grouped[z['group'],z['panel'],z['method']].append(z)
    for (g,p,m),rows in grouped.items():
        r=aggregate(rows)
        a=dict(group=g,panel=p,method=m,tok_s=r['decode']['value'],lo=r['decode']['ci95'][0],hi=r['decode']['ci95'][1],
           eos_rate=r['eos']/len(rows),length_rate=1-r['eos']/len(rows),output_p50=np.median([v['output_tokens'] for v in rows]),
           e2e_tps=r['end_to_end']['value'])
        a.update({k:v for k,v in r.items() if not isinstance(v,dict)})
        aggregates.append(a)
        for ref in ['utility','v2','fixed5','svip-opt','dloop-full','interval','ar']:
            if ref==m or (g,p,ref) not in grouped:continue
            controls={(z['key'],z['repeat']):z for z in grouped[g,p,ref]}
            cand=[v for v in rows if (v['key'],v['repeat']) in controls]
            if not cand:continue
            b=[controls[v['key'],v['repeat']] for v in cand]
            assert all(c['gpu_uuid']==t['gpu_uuid'] for c,t in zip(cand,b))
            detail=pairing(cand,b)
            pairs.extend(dict(panel=p,**y) for y in detail)
            for scope,entry in paired_stat(cand,b,detail).items():
                comp.append(dict(group=g,panel=p,candidate=m,reference=ref,scope=scope,**entry))
    csvout(out/(label+'-summary.csv'),aggregates)
    csvout(out/(label+'-pairs.csv'),pairs)
    csvout(out/(label+'-statistics.csv'),comp)
    csvout(out/(label+'-requests.csv'),[{k:v for k,v in row.items() if k not in ('ids','torch_allocator')} for row in records.values()])
    print(label,len(records),len(aggregates),len(pairs))

def behavior(root,records,out):
    hist=defaultdict(Counter);meas=defaultdict(Counter);paths=[]
    for key,r in records.items():
        if r['method']=='ar':continue
        src=root/'results'/r['archive']
        rows=read(src/'rounds'/(r['rid']+'.json'))
        idx=r['group'],r['method']
        h=hist[idx];d=meas[idx]
        for i,s in enumerate(rows):
            d['rounds']+=1;d['actual_steps']+=sum(s['bursts']);d['segments']+=len(s['bursts'])
            d['host_wait_us']+=s['sync_ns']*.001;d['switch_us']+=s['switch_ns']*.001
            for m,a in zip(s['decisions'],s['actions']):
                h[m]+=1
                d['actions']+=1
                if a<0:d[f'CONTINUE_{-a}']+=1
                else:d['STOP' if a==m else 'direct_lock']+=1
            if r['repeat']==0 and r['method'] in ('v2','utility'):
                paths.append(dict(group=idx[0],method=idx[1],key=r['key'],round=i,depth=s['k'],commit=s['after']-s['before'],
                         position=s['before'],decisions=s['decisions'],actions=s['actions']))
    rows=[]
    for k,d in sorted(meas.items()):
        n=d['rounds']
        rows.append(dict(group=k[0],method=k[1],rounds=n,avg_burst=d['actual_steps']/max(1,d['segments']),
          **{name:d[name]/n for name in ('host_wait_us','switch_us')},
          **{name:d[name]/d['actions'] if d['actions'] else None for name in ('STOP','direct_lock',*[f'CONTINUE_{i}' for i in range(1,5)])},
          **{f'visit_{m}':hist[k][m]/n for m in range(1,15)}))
    csvout(out/'action-frequency.csv',rows)
    csvout(out/'traces-r0.csv',paths)

def collect(root,cap):
    records={}
    from dualbind import schedule
    for name,part in schedule['parts'].items():
        if part['cap']!=cap and part['suite']!='ar':continue
        data=stage(root,root/'results'/name)
        assert not records.keys()&data.keys()
        records.update(data)
    out=root/'online'/f'k{cap}'
    summary(records,out,'new')
    behavior(root,records,out)
    write(out/'audit.json',dict(pass_unique=len(records),cap=cap,repeats=3,ar_source='ar-7'))
    return records

if __name__=='__main__':
    cmd=sys.argv[1];d=Path(sys.argv[2])
    if cmd=='stage':print('checked',len(stage(d,Path(sys.argv[3]))))
    if cmd=='original':
        old=Path(sys.argv[3])
        records=registry(old)[-1]
        summary(records,d/'prior','table1' if len(records)==5376 else 'partial')
    if cmd=='online':
        a=collect(d,7);b=collect(d,15)
        join={}
        for name,data in [('7',a),('15',b)]:
            for (g,k,r,m),v in data.items():
                if m in ('utility','v2'):
                    join[g,k,r,m+name]=dict(v,method=m+name)
        comp=[]
        for g in ('speed8','speed32'):
            for m,r in [('utility15','utility7'),('v215','v27'),('v215','utility7')]:
                f=lambda method:[join[i] for i in sorted(join) if i[0]==g and i[-1]==method]
                x,y=f(m),f(r)
                prompts=read(d/'panel/new-test.json')['prompts']
                assert len(prompts)==len({p['key'] for p in prompts})==128
                expected={(p['key'],rep,p['input_sha256']) for p in prompts if p['group']==g for rep in range(3)}
                assert len(expected)==64*3
                identity=lambda row:(row['key'],row['repeat'],row['input_sha256'])
                assert len(x)==len(y)==len(expected)
                assert {identity(c) for c in x}=={identity(t) for t in y}==expected
                assert all(identity(c)==identity(t) and c['gpu_uuid']==t['gpu_uuid'] for c,t in zip(x,y,strict=True))
                p=pairing(x,y)
                for scope,stat in paired_stat(x,y,p).items():
                    comp.append(dict(group=g,candidate=m,ref=r,scope=scope,**stat))
        csvout(d/'online/horizon.csv',comp)
