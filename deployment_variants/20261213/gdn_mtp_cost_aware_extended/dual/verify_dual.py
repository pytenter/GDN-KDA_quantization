"""Validate unique physical requests, AR sharing, prompt locality and device totals."""
import csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
from dualbind import route,schedule,u
from prepare import read,file_hash

def check(root):
    req = {}
    by_device=defaultdict(list)
    matched={}
    expected={}
    for name,x in schedule['parts'].items():
        receipt=u/'ops'/f'{name}.exit'
        assert receipt.read_text().strip()=='0',name
        assert (u/'checks'/f'{name}.audit').read_text().strip()==f"checked {x['requests']}"
        for case in read(root/'panel/new-test.json')['prompts']:
            if case['key'] not in x['keys']:continue
            key=(case['group'],case['key'],x['rep'])
            assert matched.setdefault(key,x['gpu'])==x['gpu']
            for method in x['methods'][case['group']]:
                k=key+(method,0 if method=='ar' else x['cap'])
                assert k not in expected
                expected[k]=(x['gpu'],name,case['input_sha256'])
    assert len(matched)==384 and len(expected)==9408
    for cap in (7,15):
        f=root/'online'/f'k{cap}'/'new-requests.csv'
        with f.open() as h: data=list(csv.DictReader(h))
        assert len(data)=={7:4608,15:5184}[cap]
        seen=set()
        for rec in data:
            g,key,rep,m=rec['group'],rec['key'],int(rec['repeat']),rec['method']
            k=(g,key,rep,m,0 if m=='ar' else cap)
            assert k not in seen
            seen.add(k)
            card,archive,token_hash=expected[k]
            assert card==rec['gpu_index'] and schedule['devices'][card]==rec['gpu_uuid']
            assert rec['archive']==archive and rec['input_sha256']==token_hash
            if k in req:
                assert m=='ar' and req[k]['output_sha256']==rec['output_sha256'] and req[k]['seconds']==rec['seconds']
                continue
            req[k]=rec
            by_device[card,g,k[-1],m].append(rec)
    assert set(req)==set(expected)
    counts=Counter(v['gpu_index'] for v in req.values())
    assert counts==schedule['counts']
    summary=[]
    for (device,group,cap,method),items in sorted(by_device.items()):
        n=sum(int(r['decode_tokens']) for r in items)
        t=sum(float(r['decode_seconds']) for r in items)
        summary.append(dict(device=device,group=group,cap=cap,method=method,requests=len(items),decode_n=n,decode_sec=t,tok_s=n/t))
    with (root/'online/device-summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    report=dict(requests=len(req),paired_prompt_repeats=len(matched),ar_reused=384,counts=counts,
                frozen=file_hash(u/'ops/dual.sha256'),schedule=file_hash(u/'plan.json'))
    (root/'online/dual-verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':check(Path(sys.argv[1]))
