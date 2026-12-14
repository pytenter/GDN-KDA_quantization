"""Authenticate the existing queue one complete stage at a time, without writes to it."""
from pathlib import Path
import collections, sys, itertools, csv, json
from prepare import file_hash,read
from plan import write
from summarize_online import registry, METHODS, aggregate, pairing
def audit(source,destination):
    plan,prompts,stages,sources,rows=registry(source)
    want={(c['group'],key,r,m) for key,c in prompts.items() for r in range(3) for m in METHODS}
    assert len(want)==5376 and rows.keys()<=want
    assert len({p["prompt_id"] for p in prompts.values()})==128
    dest=destination/'prior'
    dest.mkdir(exist_ok=True)
    records=[]
    for group,panel,repeat,method in itertools.product(('speed8','speed32'),('primary','confirmation'),range(3),METHODS):
        keys=[k for k,p in prompts.items() if p['group']==group and (p['index']<32)==(panel=='primary')]
        found=[rows[group,k,repeat,method] for k in keys if (group,k,repeat,method) in rows]
        assert len(keys)==32 and all(r['panel']==panel for r in found)
        records.append(dict(group=group,panel=panel,repeat=repeat,method=method,verified=len(found),
                            unaccounted=[k for k in keys if (group,k,repeat,method) not in rows]))
    write(dest/'inventory.json',dict(source_stages=stages,source_seals=sources,authenticated=len(rows),goal=5376,groups=records))
    print('verified',len(rows),collections.Counter(r['archive'] for r in rows.values()))
    if len(rows)==5376:
        assert len(stages)==12 and all(v['completed'] for v in stages.values())
        write(dest/'closed.json',dict(verified=5376,inventory=file_hash(dest/'inventory.json')))
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
