from pathlib import Path
import subprocess,csv,hashlib,math,io,sys,collections,os
if not __debug__:raise SystemExit("do not use -O")
loc=Path(__file__).resolve().parent
ref='6fe1c592c1f0d818a27785cbf8de667ad20ca786:results/draftlatch_single104_20261229_2330/'
def get(file):
    return subprocess.check_output(['git','-C',sys.argv[1],'show',ref+file])
def rr(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
s=get('requests.csv')
assert hashlib.sha256(s).hexdigest()=='9c2918afe3afd554e7dae4ef3187dff5c62d561817d4585272c5caea18adb28a'
raw=rr(s)
legacy=rr((loc/'DL1536_4090/data/reuse.csv').read_bytes())
byid={r['job_id']:r for r in raw if r['phase']=='02_eval' and r['dataset'] in ('MT','GSM') and r['arm'] in ('ar','static5','stepwise','single104')}
assert len(byid)==len(legacy)==2048
for row in legacy:
    old=byid.pop(row['job_id'])
    assert all(old[k]==v for k,v in row.items()) and old['audit_ok']=='1'
assert not byid
print('PASS original requests.csv SHA256 and 2048/2048 exact historical rows. MT and GSM only.')
contr=rr(get('abl_comparisons.csv'))
for m in ['9B','4B']:
  for clock in ['decode','e2e']:
    x={q['control']:1+float(q['gain_pct'])/100 for q in contr if q['dataset']=='Mean' and q['clock']==clock and q['arm']=='single104' and q['model']==m}
    print(m,clock, 'Step/S5, DL/Step, DL/S5',*[round((r-1)*100,4) for r in [x['static5']/x['stepwise'],x['stepwise'],x['static5']]])
print('Historical tasks',collections.Counter(x['dataset'] for x in contr if x['clock']=='decode' and x['arm']=='single104' and x['control']=='stepwise'))
panel=[q for q in raw if q['phase'] in ('02_eval','03_devabl') and 'abl' in q['role'] and q['arm'] in ('static5','stepwise','single104')]
out=[]
for m in ('9B','4B'):
 def gm(a):
    return math.exp(sum(math.log(x) for x in a)/len(a))
 for a,b,label in [('stepwise','static5','Step / S5'),('single104','stepwise','DL / Step'),('single104','static5','DL / S5')]:
    def cell(d,g,v):
        rr=[q for q in panel if (q['model'],q['dataset'],q['gpu'],q['arm'])==(m,d,g,v)]
        def total(k):return math.fsum(float(q[k]) for q in rr)
        n,o,t,c,s,e=[total(k) for k in ('rounds','decode_tokens','decode_seconds','calls','output_tokens','seconds')]
        return dict(output=o/n,time=t/n,calls=c/o,decode=o/t,e2e=s/e)
    pts={}
    for d in ['MT','GSM','HE','8K','32K']:
        per=[]
        for g in ('0','1'):
            aa,bb=[cell(d,g,arm) for arm in (a,b)]
            per.append({k:aa[k]/bb[k] for k in aa})
        pts[d]={k:gm([x[k] for x in per]) for k in aa}
    point={k:100*(gm([pts[d][k] for d in ('MT','GSM','HE')]+[gm([pts['8K'][k],pts['32K'][k]])])-1) for k in aa}
    for ck in ('decode','e2e'):
        scores={x['control']:float(x['gain_pct'])/100+1 for x in contr if x['model']==m and x['dataset']=='Mean' and x['clock']==ck}
        scores['single104']=1.
        assert abs(point[ck] - (scores[b]/scores[a]-1)*100)<1e-7
    out.append(dict(model=m,contrast=label,**point))
    print(m,label,*[round(x,3) for x in point.values()])
with (loc/'historical_table.csv').open('w') as f:
    w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
