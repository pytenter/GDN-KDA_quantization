"""Check point estimates from raw card-level token/time sums, without NumPy."""
import math, csv, json, hashlib, sys
from pathlib import Path
from collections import defaultdict
from grid import REF,TAUS,BLOCKS
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def direct(rows,blocks,ar):
    ds=('MT','GSM','HE','8K','32K')
    ms=('9B','4B')
    candidates=sorted(set(sum(blocks.values(),[])))
    groups=defaultdict(list)
    for x in rows:
        if x['arm']=='ar':continue
        base=ar[x['ref_ar']]
        for k in ('unit','gpu','turn','model','dataset','decode_tokens','output_tokens'):
            if x[k]!=base[k]:raise ValueError('AR alignment '+k)
        groups[x['block'],x['tau'],x['model'],x['dataset'],x['gpu']].append(x)
    def geom(x):return math.prod(x)**(1/len(x))
    def rate(a):
        return sum(int(x[nt])for x in a)/math.fsum(float(x[dur])for x in a)
    results={}
    for c,nt,dur in [('decode','decode_tokens','decode_seconds'),('e2e','output_tokens','seconds')]:
        for t in candidates:
            b=next(b for b,ts in blocks.items() if t in ts)
            for m in ms:
                by={}
                for d in ds:
                    vals=[]
                    for g in '01':
                        a=groups[b,t,m,d,g];ref=groups[b,REF,m,d,g]
                        ids=lambda xs:sorted(x['ref_ar'] for x in xs)
                        if not a or ids(a)!=ids(ref) or len(set(ids(a)))!=len(a):raise ValueError('incomplete pairing')
                        vals.append(rate(a)/rate(ref))
                    by[d]=results[c,m,d,t]=geom(vals)
                results[c,m,'Mean',t]=geom([by['MT'],by['GSM'],by['HE'],geom([by['8K'],by['32K']])])
            for d in (*ds,'Mean'):
                results[c,'Both',d,t]=geom([results[c,m,d,t]for m in ms])
    return results
def rank(points):
    return sorted((t for c,m,d,t in points if (c,m,d)==('decode','Both','Mean')),
        key=lambda t:(-round(math.log(points['decode','Both','Mean',t]),12),abs(int(t[-2:])-40),t))
def check(points,table):
    z={(x['clock'],x['model'],x['dataset'],x['tau']):float(x['gain_pct']) for x in table}
    if len(table)!=len(z) or set(z)!=set(points):raise ValueError('point coverage')
    errors=[abs(100*(v-1)-z[k]) for k,v in points.items()]
    if not all(math.isfinite(e) and e<1e-8 for e in errors):raise ValueError('point mismatch')
    return max(errors)
def collect(root,ph):
    p=root/ph
    audit=json.loads((p/'audited.json').read_bytes())
    paths=[p/('gpu'+g+'.done.csv')for g in '01']
    if audit['receipts']!={x.name:digest(x)for x in paths}:raise ValueError('changed receipts')
    return sum((read(x)for x in paths),[])
if __name__=='__main__':
    root=Path(sys.argv[1]);screen=collect(root,'07_tau');new=collect(root,'09_retest')
    ar={x['job_id']:x for x in screen if x['arm']=='ar'}
    if len(ar)!=256 or len(new)!=1024:raise ValueError('coverage')
    score=direct(screen,BLOCKS,ar)
    sel=[t for t in rank(score)if t!=REF][:3]
    lock=json.loads((root/'shortlist.json').read_bytes())
    if sel!=lock['candidates']:raise ValueError('selection drift')
    for name,points in [('screen',score),('retest',direct(new,{'R':[REF,*sel]},ar))]:
        err=check(points,read(root/'tables'/(name+'_comparison.csv')))
        order=rank(points)
        if order!=[x['tau']for x in read(root/'tables'/(name+'_ranking.csv'))]:raise ValueError('order drift')
        print(name,len(points),'points verified, maximum error in percentage points',err,'winner',order[0])
