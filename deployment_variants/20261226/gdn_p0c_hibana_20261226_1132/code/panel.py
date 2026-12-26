"""Private helper. Reads only the requested input files from the sealed formal run."""
from design import *
import gzip,sys
def read_panel(root,local):
    f=Path(root)
    if f.is_file():
        assert os.environ.get('PANEL_SHA')==sha(f),'Set PANEL_SHA from the trusted export receipt.'
        with gzip.open(f,'rt') as t:v=json.load(t)
        assert v['origin']==ORIG
        data=v['inputs']
    else:
        data={}
        for part,name in [('speed','inputs.json'),('short','messages.jsonl')]:
            if not local and part=='short':continue
            d=f/part
            assert sha(d/'protocol.json')==ORIG[part],'original formal protocol digest'
            pr=rd(d/'protocol.json')
            for k in ['private/'+name,'selection.csv']:
                assert pr['files'][k]==sha(d/k),k
            if part=='speed':
                pool=rd(d/'private'/name)
                data['speed']={r['unit']:dict(input_ids=pool[r['unit']]['input_ids'],input_sha256=r['fingerprint']) for r in rows(d/'selection.csv')}
            else:
                lines=map(json.loads,(d/'private'/name).read_text().splitlines())
                data['short']={x['unit']:x['user_messages'] for x in lines}
    assert len(data['speed'])==64
    seen=set()
    for r in rows(HERE/'data/speed.csv'):
        v=data['speed'][r['unit']]
        assert len(v['input_ids'])==int(r['length']) and ih(v['input_ids'])==v['input_sha256']
        seen.add(v['input_sha256'])
    assert len(seen)==64 and seen.isdisjoint(x['fingerprint'] for x in rows(HERE/'data/dev.csv'))
    if local:
        assert len(data['short'])==320
        for x in rows(HERE/'data/short.csv'):
            msg=data['short'][x['unit']]
            assert len(msg)==(2 if x['dataset']=='MT' else 1)
            if x['dataset']=='HE':
                p='Complete the following Python function. Return the complete Python code only, without Markdown or explanation.\n\n'
                assert msg[0].startswith(p)
                msg=[msg[0][len(p):]]
            assert h((json.dumps(msg,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode())==x['prompt_hash']
    return data
if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and len(sys.argv)==3,'python -B panel.py /original/formal /new/private-inputs.json.gz'
    src,dst=map(Path,sys.argv[1:])
    assert src.is_dir() and not dst.exists()
    b=gzip.compress(raw(dict(origin=ORIG,inputs=read_panel(src,True))),mtime=0)
    save(dst,b);print('PANEL_SHA='+sha(dst))
