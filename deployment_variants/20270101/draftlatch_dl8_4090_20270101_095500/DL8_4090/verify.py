"""Independent verification of the anonymized release. No engine or GPU imports."""
import csv,json,hashlib,math,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(ok,msg):
    if not ok:raise ValueError(msg)
def near(x,y):
    check(math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-8),(x,y))
def total(q,clock):
    if clock=='decode':a,b='decode_tokens','decode_seconds'
    else:a,b='output_tokens','seconds'
    return sum(int(x[a]) for x in q)/math.fsum(float(x[b]) for x in q)
def resample(q,plan,d,cl=False):
    # Independent computation of the four primary intervals, resampling columns by paired ID.
    g=defaultdict(dict)
    for u,meth in q.items():
        name='RB-00-0932' if cl and u=='RB-00-2255' else u
        st=plan[u]['stratum'] if d=='RB' else 'whole'
        arr=[float(meth[a]['decode_seconds']) for a in ('fixed_dev','single104')]
        g[st][name]=g[st].get(name,np.zeros(2))+arr
    rng=np.random.default_rng(4461+int(d=='AH')+2*int(cl))
    tt=np.zeros((50000,2))
    for st in sorted(g):
        vals=np.array([g[st][k] for k in sorted(g[st])])
        n=len(vals)
        tt+=rng.multinomial(n,[1/n]*n,size=len(tt))@vals
    return tt[:,0]/tt[:,1]
def ci(row,draw,adj):
    q=np.quantile(100*(draw-1),[.025,.975,.00625,.99375])
    near(row['lo95'],q[0]);near(row['hi95'],q[1])
    if adj:near(row['lo_family4'],q[2]);near(row['hi_family4'],q[3])
def verify(dst):
    required={'rates.csv','effects.csv','dev_grid.csv','timings.csv','protocol.json','telemetry.json','REPORT.zh.md','rb_cluster.csv','ordering.csv'}
    checks=(dst/'SHA256SUMS').read_text().splitlines()
    check(len(checks)==9 and {l[66:] for l in checks}==required,'release contents')
    for line in checks:check(sha(dst/line[66:])==line[:64],line[66:])
    proto=json.loads((dst/'protocol.json').read_text())
    manifest=HERE/'panel/manifest.csv'
    check(proto['manifest']==sha(manifest) and proto['bootstrap']==50000 and proto['cap']==1024 and proto['tau']==.40,'protocol')
    plan={x['id']:x for x in load(manifest)}
    check(len(plan)==240 and len({x['sha256'] for x in plan.values()})==240,'panel')
    rows=load(dst/'timings.csv')
    parts=defaultdict(dict)
    for r in rows:
        m,u,a=r['model'],r['unit'],r['arm']
        p=plan[u];d=p['suite']
        check(m in ['9B','4B'] and r['dataset']==d and r['ids_equal']=='1',u)
        check(r['phase']==('01_dev' if p['split']=='pilot' else '02_holdout'),u+' leakage')
        check(a not in parts[m,d,u],u+' duplicate')
        parts[m,d,u][a]=r
        n=int(r['output_tokens']);t=float(r['seconds']);dt=float(r['decode_seconds'])
        check(1<=n<=1024 and n==1+int(r['decode_tokens']) and math.isfinite(t) and 0<=dt<t and (n==1 or dt>0),u+' counts')
        if r['actual_arm'].startswith('fixed'):
            h=list(map(int,r['depth_hist'].split()))
            check(len(h)==15 and sum(h)==int(r['rounds'])==h[int(r['actual_arm'][5:])-1],u+' k')
    check(len(rows)==5120 and len(parts)==480,'counts')
    dev=['ar']+['fixed'+str(i) for i in range(1,16)]
    arms=['ar','fixed_dev','dv','specpp','svip-tuned','owo','ucbspec','single104']
    for (m,d,u),part in parts.items():
        check(set(part)==set(dev if plan[u]['split']=='pilot' else arms),u+' arms')
        check(len({(r['input_tokens'],r['output_tokens'],r['stop']) for r in part.values()})==1,'unpaired '+u)
        check(all(r['actual_arm']==a for a,r in part.items() if a!='fixed_dev'),u+' wrong method')
    def table(name,keys,count):
        z={tuple(r[k] for k in keys.split()):r for r in load(dst/(name+'.csv'))}
        check(len(z)==count,name)
        return z
    g=table('dev_grid','model dataset k',60)
    rates=table('rates','model dataset arm',32)
    eff=table('effects','model dataset control clock',84)
    sens=table('rb_cluster','model dataset',2)
    for m in ('9B','4B'):
        results={};draws=[]
        for d in ('RB','AH'):
            xx=[v for (mm,dd,u),v in parts.items() if m==mm and d==dd and plan[u]['split']=='pilot']
            yy={u:v for (mm,dd,u),v in parts.items() if m==mm and d==dd and plan[u]['split']=='holdout'}
            check(len(xx)==40 and len(yy)==80,'split')
            vals=[total([q[a] for q in xx],'decode') for a in dev[1:]]
            best=1+vals.index(max(vals))
            check(proto['choices'][m+'/'+d]==best and all(q['fixed_dev']['actual_arm']==dev[best] for q in yy.values()),'depth lock')
            for k,v in enumerate(vals,1):
                r=g[m,d,str(k)];near(r['tps'],v);near(r['selected'],int(k==best))
            for c in ('decode','e2e'):
                for a in arms:
                    z=total([v[a] for v in yy.values()],c)
                    results[d,c,a]=z
                    near(rates[m,d,a][c+'_tps'],z)
                    near(rates[m,d,a][c+'_x_ar'],z/results[d,c,'ar'])
            draws.append(resample(yy,plan,d))
            ci(eff[m,d,'fixed_dev','decode'],draws[-1],True)
            if d=='RB':ci(sens[m,d],resample(yy,plan,d,True),True)
        for c in ('decode','e2e'):
            for a in arms:
                results['GM',c,a]=math.sqrt(results['RB',c,a]*results['AH',c,a])
            for d in ('RB','AH','GM'):
                for a in arms[:-1]:
                    r=eff[m,d,a,c];b=results[d,c,a];dl=results[d,c,'single104']
                    near(r['dl_tps'],dl);near(r['control_tps'],b);near(r['delta_tps'],dl-b);near(r['gain_pct'],100*(dl/b-1))
        ci(eff[m,'GM','fixed_dev','decode'],np.sqrt(draws[0]*draws[1]),False)
    print('PASS | 5120 timings, 60 depth cells, 4 frozen k, 32 holdout cells, 84 effects, 4 adjusted intervals, 2 GM and 2 RB sensitivity intervals.')
if __name__=='__main__':
    p=Path(sys.argv[1]).resolve()
    verify(p/'share' if (p/'share').is_dir() else p)
