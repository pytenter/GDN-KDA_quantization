"""Integrity inventory, safe snapshots and end-of-run verification."""
from prepare import read,file_hash
from pathlib import Path
from plan import write
import sys,hashlib,json
def inventory(final=False):
    data={}
    paths=['src','analysis','fit','panel','ops','results','report','logs']
    for x in sorted(Path(k) for k in paths):
        for f in sorted(x.rglob('*')):
            if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.suffix in ('.draft','.tmp','.lock'):continue
            if f.parts[0]=='ops' and f.name in ('progress.json','telemetry.jsonl','driver.exit','status.json','events.jsonl'):continue
            if not final and f.parts[0]=="logs" and f.name.startswith(("screen-","controls-","ar-","online-")):continue
            if f.parts[0]=='logs' and f.name in ['drive','eta','heartbeat']:continue
            if not final and f.parts[0]=='results' and not (Path(*f.parts[:2])/'verified.json').exists():continue
            data[str(f)]=[f.stat().st_size,file_hash(f)]
    if final:
        assert Path('report/final/integrity.json').exists() and Path('report/extend/completion.json').exists()
    for n,h in read(Path('panel/seal.json')).items():assert file_hash(Path('panel')/n)==h
    dest=Path('checks');dest.mkdir(exist_ok=True)
    label='final' if final else 'development'
    write(dest/(label+'.json'),dict(archive=data,files=len(data),bytes=sum(x[0] for x in data.values()),base=Path('ops/base.commit').read_text().strip()))
    print(label,len(data),sum(x[0] for x in data.values()))
def check(label):
    d=read(Path('checks')/(label+'.json'))
    failures=[]
    for k,(size,h) in d['archive'].items():
        p=Path(k)
        if not p.is_file() or p.stat().st_size!=size or file_hash(p)!=h:failures.append(k)
    print(d['files'],len(failures),'mismatches',failures[:40])
    if failures:raise RuntimeError('incomplete copy')
if __name__=='__main__':
    if sys.argv[1]=='verify':check(sys.argv[2])
    else:inventory(sys.argv[1]=='final')
