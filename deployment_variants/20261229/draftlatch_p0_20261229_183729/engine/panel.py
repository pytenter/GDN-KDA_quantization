"""Read the SPEED part of a sealed formal run or a trusted export. Never export short prompts."""
from design import *
import gzip,sys
def read_panel(root):
    f=Path(root)
    if f.is_file():
        assert os.environ.get('PANEL_SHA')==sha(f),'Set PANEL_SHA from the trusted export receipt.'
        with gzip.open(f,'rt') as t:v=json.load(t)
        assert v['origin']==ORIG
        bank=v['inputs']['speed']
    else:
        d=f/'speed'
        assert sha(d/'protocol.json')==ORIG['speed'],'wrong formal run protocol'
        pr=rd(d/'protocol.json')
        for k in ['private/inputs.json','selection.csv']:
            assert pr['files'][k]==sha(d/k),k
        pool=rd(d/'private/inputs.json')
        bank={r['unit']:dict(input_ids=pool[r['unit']]['input_ids'],input_sha256=r['fingerprint']) for r in rows(d/'selection.csv')}
    assert len(bank)==64
    seen=set()
    for r in rows(HERE/'data/speed.csv'):
        v=bank[r['unit']]
        assert len(v['input_ids'])==int(r['length']) and ih(v['input_ids'])==v['input_sha256']
        seen.add(v['input_sha256'])
    assert len(seen)==64 and seen.isdisjoint(x['fingerprint'] for x in rows(HERE/'data/dev.csv'))
    return {'speed':bank}
if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and len(sys.argv)==3,'python -B panel.py /original/formal /new/private-speed.json.gz'
    src,dst=map(Path,sys.argv[1:])
    assert src.is_dir() and not dst.exists()
    b=gzip.compress(raw(dict(origin=ORIG,inputs=read_panel(src))),mtime=0)
    save(dst,b);print('PANEL_SHA='+sha(dst))

