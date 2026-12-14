"""Read-only queue progress including valid per-request receipts in an open stage."""
from pathlib import Path
from collections import Counter
import sys,datetime as dt
from summarize_online import registry,METHODS
from prepare import read
from plan import write

def record(d,old):
    now=dt.datetime.now(dt.timezone.utc)
    expected,cases,stages,sources,r=registry(old)
    counts=Counter((v['panel'],v['repeat'],v['method']) for v in r.values())
    assert len(r)==sum(counts.values())
    new=[]
    for panel in ('primary','confirmation'):
        for rep in range(3):
            for mode in ('ar','online'):
                name=f'{mode}-{panel}-r{rep}'
                exp=64 if mode=='ar' else 64*13
                methods=['ar'] if mode=='ar' else [m for m in METHODS if m!='ar']
                done=sum(counts[panel,rep,m] for m in methods)
                closed=stages.get(name,{}).get('completed',False) and (old/'ops'/(name+'.exit')).read_text().strip()=='0' if (old/'ops'/(name+'.exit')).exists() else False
                if closed:assert done==exp
                new.append(dict(panel=panel,rep=rep+1,mode=mode,stage=name,closed=closed,verified=done,expected=exp,todo=exp-done,
                        completed_by_method={m:counts[panel,rep,m] for m in methods}))
    assert sum(c['expected'] for c in new)==5376
    ops=d/'ops'
    status=dict(at=now.isoformat(),stages=new,completed=len(r),unverified=5376-len(r),closed=sum(c['verified'] for c in new if c['closed']))
    state=d/'results/scan-32'
    done=0;prefixes=0
    for c in read(state/'plan.json'):
        path=state/'receipts'/(c['key']+'.json')
        if path.is_file():
            done+=1
            prefixes+=read(path)['compared']
    status.update(scan32_cases=done,scan32_prefixes=prefixes,completed_rounds=45*prefixes)
    write(ops/'fresh-queue.json',status)
    print(status['at'],len(r),status['closed'],status['unverified'],done,prefixes)
    print([(v['stage'],v['verified'],v['todo']) for v in new if not v['closed']])
if __name__=='__main__':record(*map(Path,sys.argv[1:]))
