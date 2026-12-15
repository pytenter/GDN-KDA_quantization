"""Check released IDs, source hashes, timings and headline comparisons. No GPUs required."""
import csv, json, math, statistics, re, sys, hashlib
from collections import Counter, defaultdict
from assemble import BASE, REPO, NAMES, sources, digest

if not __debug__:
    raise RuntimeError('Run without -O')

def read(p):
    return json.loads(p.read_text())

def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def rate(rows,whole=False):
    keys=('output_tokens','seconds') if whole else ('decode_tokens','decode_seconds')
    return sum(int(v[keys[0]]) for v in rows)/math.fsum(float(v[keys[1]]) for v in rows)

def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=2e-8,abs_tol=2e-7),(a,b)

def check_panel(path,expected,prompts,reps,counts,summary,panel=''):
    src=path.name
    manifest=read(path/'manifest.json')
    runs={r['tag']:r for r in manifest['runs']}
    assert manifest['tp']==manifest['batch']==1 and manifest['max_new_tokens']==4096
    meta=read(path/'prompts.json')
    assert len(meta)==len({m['sha'] for m in meta.values()})==2*prompts
    rows=[r for r in table(path/'requests.csv') if r.get('panel','')==panel]
    assert len(rows)==expected
    used=set()
    devices=defaultdict(set)
    blocks=defaultdict(set)
    series=defaultdict(dict)
    for row in rows:
        g,k,r,m=row['group'],row['key'],int(row['repeat']),row['method']
        d=int(row['device'])
        msg=meta[k]
        assert msg['group']==g and msg['sha']==row['input_sha256'] and int(row['input_tokens'])==msg['length']
        run=runs[row['source']]
        assert d==run['device'] and run['natural_stop'] and run['seed']==1 and run['state']=='FP32' and run['ring']==32
        assert run['code_sha256'] in source_hashes and run['cap']==4096 and run['kmax']==15
        if m!='ar':
            assert run['target_split_count']==run['draft_extend_split_count']==32
            assert run['target_widths']==run['draft_extend_widths']==list(range(2,17))
            assert re.fullmatch('[0-9a-f]{64}',row['rounds_sha256'])
        assert all(re.fullmatch('[0-9a-f]{64}',row[field]) for field in ['input_sha256','output_sha256','receipt_sha256'])
        assert row['receipt_sha256'] not in used
        used.add(row['receipt_sha256'])
        assert row['finish'] in ('stop','length') and (row['finish']!='length' or int(row['output_tokens'])==4096)
        assert 0<int(row['first_tokens'])<=int(row['output_tokens'])<=4096
        assert int(row['decode_tokens'])==int(row['output_tokens'])-int(row['first_tokens'])
        assert float(row['decode_seconds'])>0 and abs(float(row['seconds'])-float(row['ttft'])-float(row['decode_seconds']))<1e-5
        assert (k,r) not in series[g,m] and r in range(reps)
        series[g,m][k,r]=row
        devices[k,r].add(d)
        blocks[k,r].add(m)
    assert len(devices)==2*prompts*reps and all(len(c)==1 for c in devices.values())
    for g,size in zip(['speed8','speed32'],counts):
        keys={k for k,v in meta.items() if v['group']==g}
        assert len(keys)==prompts
        real={k for group,k in series if group==g}
        assert len(real)==size
        for k in keys:
            assert all(blocks[k,r]==real for r in range(reps))
            if reps>1:
                assert len(set.union(*(devices[k,r] for r in range(reps))))==2
    summary_rows=table(path/summary)
    assert len(series)==len(summary_rows)
    for q in summary_rows:
        members=list(series[q['group'],q['method']].values())
        assert len(members)==prompts*reps
        close(rate(members),q['tok_s'])
        if 'end_tok_s' in q:
            close(rate(members,True),q['end_tok_s'])
            assert int(q['n'])==len(members)
        if '--table' in sys.argv:
            print(q['group'],q['method'],len(members),f'{rate(members):.3f}')
    pairs=0
    if (path/'paired.csv').exists():
        for q in table(path/'paired.csv'):
            if q.get('subset','all')!='all':
                continue
            a=series[q['group'],q['method']]
            b=series[q['group'],q['base']]
            assert a.keys()==b.keys()
            calc=lambda t,keys:rate([t[k] for k in keys])
            close(100*(calc(a,a)/calc(b,b)-1),q['delta_pct'])
            gains=[]
            for k in sorted({i[0] for i in a}):
                keys=[(k,r) for r in range(reps)]
                gains.append(100*(calc(a,keys)/calc(b,keys)-1))
            assert sum(z>0 for z in gains)==int(q['wins'])
            close(statistics.median(gains),q['median'])
            if 'same_output' in q:
                assert sum(a[k]['output_sha256']==b[k]['output_sha256'] for k in a)==int(q['same_output'])
            pairs+=1
    print(path.parent.name,src,panel,len(rows),'rows,',len(series),'rates,',pairs,'full-panel comparisons OK')
    return used

def sha_checks():
    n=0
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert digest(REPO/f)==h,f
        n+=1
    print(n,'published files verified')

if __name__=='__main__':
    source_hashes=set()
    for ver,folder in NAMES.items():
        list(sources(ver))
        source_hashes.update(q['source_sha256'] for q in read(BASE/folder/'sources.json').values())
    source_hashes.add(digest(BASE/NAMES['v3']/'screen/online3.py'))
    v3,v4=[REPO/'results'/NAMES[v] for v in ('v3','v4')]
    screen=check_panel(v3/'development',640,16,2,(10,10),'screen.csv','screen')
    control=check_panel(v3/'development',896,16,2,(14,14),'controls.csv','controls')
    core=check_panel(v3/'core_r0',1792,64,1,(13,15),'performance.csv')
    dev=check_panel(v4/'dev',768,16,2,(12,12),'T1.csv')
    test=check_panel(v4/'test',624,8,3,(13,13),'T1.csv')
    freeze=read(v4/'config/freeze.json')
    assert freeze['jobs']==digest(v4/'config/test-jobs.json')
    assert freeze['source']==digest(v4/'dev/T1.csv')
    assert all(r['controller']==freeze['controller'] for r in read(v4/'test/manifest.json')['runs'])
    assert len(dev&(screen|control))==320
    assert len(screen|control|core|dev|test)==4400
    H=lambda path:{a['sha'] for a in read(path/'prompts.json').values()}
    assert H(v3/'development')==H(v4/'dev')
    assert H(v4/'test') < H(v3/'core_r0') and not H(v4/'dev') & H(v3/'core_r0')
    print('4,400 distinct receipts. V4 development reused 320 V3 rows.')
    sha_checks()
