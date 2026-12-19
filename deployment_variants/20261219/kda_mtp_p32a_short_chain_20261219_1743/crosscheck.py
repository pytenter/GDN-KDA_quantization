"""Cross-process observer. Preserve differences in opaque, possibly inactive scratch bytes."""
from shared import *
from collections import Counter
def compare(d):
    fields='state conv target_kv draft_kv next_seed score_sha chain raw_hash k n N L'.split()
    totals=[]
    for phase in ('scan','branch','both'):
        if not (d/(phase+'_requests.csv')).exists():continue
        tag=rows(d/(phase+'_requests.csv'))[0]['job']
        smokes=sorted((Path('ops')/tag).glob('smoke-*.json'))
        assert len(smokes)==4
        if phase=='scan':
            baseline={p.name:read(p) for p in smokes};continue
        diag=[]
        for p in smokes:
            x=baseline[p.name];y=read(p)
            assert x['prefix_sha']==y['prefix_sha'] and x['full_hash']==y['full_hash']
            cnt=0
            for b in y['branches']:
                if b['kind']!='check':continue
                a=next(c for c in x['branches'] if c['kind']=='check' and c['preset']==b['k'])
                assert all(a[k]==b[k] for k in fields)
                cnt+=1
            diag.append(dict(key=x['key'],position=x['pos'],prefix_sha=x['prefix_sha'],full_kv_equal=True if x['full_hash'] else None,
                full_kv_sha=x['full_hash'],physical_digest_equal=x['snapshot']==y['snapshot'],checked_branches=cnt,fields=fields))
        base={x['prefix_sha']:x for x in stream(d/'scan_branches.jsonl.gz')}
        counts=Counter()
        for x in stream(d/(phase+'_branches.jsonl.gz')):
            z=base[x['prefix_sha']]
            assert all(x[f]==z[f] for f in ('prefix','key','fold','pos','turn','remaining'))
            counts['starts']+=1
            counts['same_snapshot_digest']+=int(z['snapshot']==x['snapshot'])
            for r in x['branches']:
                a=next(s for s in z['branches'] if s['kind']=='check' and s['preset']==r['k'])
                assert all(a[f]==r[f] for f in ('raw_hash','L','N','end','n'))
                counts['branches']+=1
        totals.append(dict(phase=phase,smoke=diag,counts=counts))
    put(d/'crosscheck.json',totals)
    for s in totals:print(s['phase'],s['counts'])
if __name__=='__main__':compare(Path('results'))
