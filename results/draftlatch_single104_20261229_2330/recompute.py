"""Offline verification of the public DL20556 snapshot. Python 3.10+ and NumPy."""
import collections,csv,hashlib,io,json,math,os
from pathlib import Path
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
import numpy as np
base=Path(__file__).resolve().parent

def need(ok,reason):
    if not ok: raise ValueError(reason)

def load(name):
    with (base/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def compare(name,computed):
    stored=load(name+".csv")
    need(len(stored)==len(computed),name+" size")
    for i,(a,b) in enumerate(zip(stored,computed),2):
        need(a.keys()==b.keys(),name+" fields")
        for field,text in a.items():
            if text==str(b[field]):continue
            need(math.isclose(float(text),float(b[field]),rel_tol=1e-10,abs_tol=1e-10),f"{name} row {i} {field}")
    print(name,len(computed),"OK")

# Ported from the frozen report.py and diagnostics.py. All time values use seconds.
def weights(cells,seed=446,B=10000):
    w=np.zeros((B,len(cells)));rng=np.random.default_rng(seed)
    for c in sorted(set(cells)):
        idx=[i for i,v in enumerate(cells) if v==c]
        w[:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
    return w
TASKS=['MT','GSM','HE','8K','32K']
def interval(x,a=.05):
    return [float(v) for v in np.quantile(x[1:],[a/2,1-a/2])]
def group(rows,keys):
    ans=collections.defaultdict(list)
    for x in rows:ans[tuple(x[k] for k in keys)].append(x)
    return ans
def metrics(rows,family,n):
    rates=[];diff=[];depth=[];pergpu=[]
    ours='history_cf' if family=='cf' else 'single104'
    lab=lambda x:'tau'+x['tau'] if family=='tau' and x['arm']!='ar' else x['arm']
    if family=='tau':ours='tau0.40'
    panels=group(rows,['model','dataset','gpu'])
    for m in ['9B','4B']:
        arms=sorted({lab(x) for x in rows if x['model']==m})
        ref='latest_cf' if family=='cf' else 'ar'
        arms.remove(ref);arms.insert(0,ref)
        shape=(2,n+1,len(arms));avg=np.zeros(shape)
        def record(d,A,S):
            for ix,c in enumerate(('decode','e2e')):
                for i,a in enumerate(arms):
                    v=np.exp(A[ix,:,i]);lo,hi=interval(v)
                    rates.append(dict(model=m,dataset=d,clock=c,arm=a,tok_s=S[i,2*ix]/S[i,2*ix+1] if S is not None else '',ref=ref,xref=v[0],lo95=lo,hi95=hi))
                    if a==ours:continue
                    gain=100*np.expm1(A[ix,:,arms.index(ours)]-A[ix,:,i]);lo,hi=interval(gain)
                    tail=.005 if family=='main' and a=='fixed_dev' else .0025 if family=='abl' and a in ('static5','stepwise') else 0
                    if ix or d=='Mean':tail=0
                    lower,upper=interval(gain,tail) if tail else ('','')
                    diff.append(dict(model=m,dataset=d,clock=c,arm=ours,control=a,gain_pct=gain[0],lo95=lo,hi95=hi,adjusted_coverage=1-tail if tail else '',lower=lower,upper=upper))
        for d in (TASKS[-2:] if family=='cf' else TASKS):
            effects=np.zeros(shape);sums=np.zeros((len(arms),4))
            for g in '01':
                sub=panels[m,d,g];units=sorted({(r['stratum'],r['unit']) for r in sub})
                need(len(units)>0,'missing card '+family+m+d+g)
                idx={u:i for i,(h,u) in enumerate(units)}
                mat=np.zeros((len(units),len(arms),4))
                for r in sub:mat[idx[r['unit']],arms.index(lab(r))]+=list(map(float,[r[k] for k in ('decode_tokens','decode_seconds','output_tokens','seconds')]))
                need(np.all(mat[:,:,1]>0) and np.all(mat[:,:,[0,2]]==mat[:,0:1,[0,2]]),'paired counts')
                rng=np.random.default_rng(446+2*TASKS.index(d)+int(g));counts=np.ones((n+1,len(units)))
                for h in sorted({h for h,u in units}):
                    ids=[i for i,(v,u) in enumerate(units) if h==v]
                    counts[1:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n)
                sums+=mat.sum(axis=0)
                for ix,c in enumerate(('decode','e2e')):
                    sec=counts@mat[:,:,ix*2+1]
                    effects[ix]+=.5*np.log(sec[:,[0]]/sec)
                    for i,a in enumerate(arms):
                        tokens=int(mat[:,i,2*ix].sum())
                        pergpu.append(dict(model=m,dataset=d,gpu=g,arm=a,clock=c,tokens=tokens,seconds=sec[0,i],tok_s=tokens/sec[0,i],units=len(units)))
            record(d,effects,sums)
            avg+=effects*(.5 if family=='cf' else .125 if d.endswith('K') else .25)
            for a in arms:
                if a=='ar':continue
                sub=[x for g in '01' for x in panels[m,d,g] if lab(x)==a]
                hist=np.sum([list(map(int,x['depth_hist'].split())) for x in sub],axis=0)
                R=int(hist.sum());tot=lambda f:sum(int(r[f]) for r in sub)
                need(R==tot('rounds') and R>0,'histogram')
                depth.append(dict(model=m,dataset=d,arm=a,rounds=R,verifies=tot('verifies'),depth=tot('proposed')/R,
                      accepted_per_round=tot('accepted')/R,delivered_per_round=tot('decode_tokens')/R,calls=tot('calls'),accept_rate=tot('accepted')/tot('proposed'),
                      **{'k'+str(i+1):int(h) for i,h in enumerate(hist)}))
        record('Mean',avg,None)
    return dict(rates=rates,comparisons=diff,depth=depth,by_gpu=pergpu)
def cost(rows):
    by=collections.defaultdict(dict)
    for r in rows:
        a=r['arm']
        if a!='ar':by[r['model'],r['dataset'],r['gpu'],r['unit'],r['rep'],int(a[4:])][a[:4]]=r
    need(len(by)==256,'cost pairs')
    pairs=[]
    for (m,d,g,u,r,k),p in by.items():
        a,b=p['lock'],p['read']
        need(all(a[x]==b[x] for x in ('ref_ar','depth_hist','verifies','accepted','rounds','decode_tokens')), 'cost trajectory statistics')
        pairs.append(dict(model=m,dataset=d,gpu=g,unit=u,rep=r,k=k,stratum=a['stratum'],delta=float(b['decode_seconds'])-float(a['decode_seconds']),verifies=int(a['verifies'])))
    out=[]
    for (m,d,k),p in group(pairs,['model','dataset','k']).items():
        by_unit=group(p,['gpu','stratum','unit']);keys=sorted(by_unit)
        need(len(keys)==8 and all(len(v)==2 for v in by_unit.values()),'paired cost coverage')
        w=weights([(g,h) for g,h,u in keys])
        v=np.array([[sum(x['delta']*1e6 for x in by_unit[u]),sum(x['verifies'] for x in by_unit[u])] for u in keys])
        lo,hi=np.quantile((w@v[:,0])/(w@v[:,1]),[.025,.975])
        out.append(dict(model=m,dataset=d,k=k,pairs=len(p),microsec=v[:,0].sum()/v[:,1].sum(),lo95=lo,hi95=hi))
    return pairs,out

def check():
    meta=json.loads((base/"audit.json").read_text())
    rows,qual=load("requests.csv"),load("qualification.csv")
    need(len(rows)==20556 and len(qual)==464,"coverage")
    plan=io.StringIO()
    w=csv.DictWriter(plan,list(rows[0])[:17],lineterminator="\n",extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    need(hashlib.sha256(plan.getvalue().encode()).hexdigest()==meta["jobs_sha256"]==
         "e26006c5ea1f7c64a19dc81b620f6525b17345f27767d5c57c528f44f50b293c","frozen jobs")
    all_rows=qual+rows
    index={x["job_id"]:x for x in all_rows}
    need(len(index)==21020,"duplicate id")
    for stage,values in meta["stages"].items():
        for gpu in "01":
            need(sum(x["phase"]==stage and x["gpu"]==gpu for x in all_rows)==values["n"]//2,"shards")
    for x in all_rows:
        ref=index[x["ref_ar"]]
        need(ref["arm"]=="ar" and x["audit_ok"]==x["ids_equal"]=="1","audit status")
        need(all(x[k]==ref[k] for k in ("model","gpu","unit","turn","dataset","input_tokens","output_tokens","stop","cap")),"AR pairing")
        need(1+int(x["decode_tokens"])==int(x["output_tokens"])<=int(x["cap"]),"lengths")
        if x["arm"]!="ar":
            hist=list(map(int,x["depth_hist"].split()))
            need(sum(hist)==int(x["rounds"]) and sum(i*n for i,n in enumerate(hist,1))==int(x["proposed"]),"depth")
    need(sum(x["arm"]!="ar" for x in rows)==meta["matched_speculative"],"match count")
    print("Plan, stage, pairing and depth counts OK")
    fixed=group([r for r in rows if r["phase"]=="01_dev" and r["arm"]!="ar"],["model","dataset","arm"])
    choices={}
    for m in ("4B","9B"):
        for d in TASKS:
            def speed(k):
                rr=fixed[m,d,"fixed"+str(k)]
                return sum(int(x["decode_tokens"])for x in rr)/sum(float(x["decode_seconds"])for x in rr)
            choices[m+"/"+d]=max(range(1,16),key=speed)
    compare("fixed",[dict(workload=w,k=k) for w,k in sorted(choices.items())])
    for r in rows:
        if r["arm"]=="fixed_dev":
            need(r["actual_arm"]=="fixed"+str(choices[r["model"]+"/"+r["dataset"]]),"fixed arm")
    for fam,size in (("main",7168),("abl",3328),("cf",128),("tau",960)):
        data=[r for r in rows if fam in r["role"].split("+")]
        need(len(data)==size,fam)
        for table,calc in metrics(data,fam,10000 if fam=="cf" else 50000).items():
            compare(fam+"_"+table,calc)
    pairs,costs=cost([r for r in rows if r["phase"]=="06_cost"])
    compare("cost_pairs",pairs)
    compare("cost",costs)
    q=load("quality_pairs.csv")
    need(meta["queue_audited"] and meta["scored"] and meta["quality_pending"]==0,"stage status")
    evidence=json.loads((base/"sandbox_check.json").read_text())
    need(evidence["image"]=="b073606a73178ba2c1c10f32312ad92e97ef2cbc6cd790e871f9dda07cd4ff02" and evidence["rc"]==0 and evidence["reference_passed"]==164 and evidence["new_cases"]==39,"isolated grading")
    rq=group([z for z in rows if z["phase"]=="08_quality"],["model","unit"])
    known=set()
    new=collections.Counter()
    for x in q:
        key=(x["model"],x["unit"])
        need(key not in known and key in rq,"quality key")
        known.add(key)
        pair=rq[key]
        need(len(pair)==2 and {r["arm"] for r in pair}=={"ar","single104"},"quality arms")
        need(all(r["cap"]=="2048" and r["dataset"]==x["dataset"] and r["stop"]==x["stop"] and r["ids_equal"]==x["a1_equals_single104"]=="1" for r in pair),"quality consistency")
        need(x["correct"] in ("0","1") and x["status"]!="pending","complete score")
        if x["dataset"]=="HE":
            need(x["correct"]==str(int(x["status"]=="passed")) and x["score_source"] in {"archived_A1_exact","isolated_rescore"},"HE outcomes")
            if x["score_source"]=="isolated_rescore":new[x["status"]]+=1
        else:need(x["dataset"]=="GSM" and x["score_source"] in {"gsm_rescored","archived_A1_exact"},"GSM outcomes")
    need(known==set(rq) and len(q)==2966,"quality coverage")
    codes={"41":"passed","42":"syntax","43":"failed","44":"runtime","142":"timeout","152":"timeout"}
    counts=collections.Counter()
    for k,v in evidence["status_counts"].items():counts[codes[k]]+=v
    need(new==counts,"HE runtime counts")
    print("Isolated scoring 164 reference checks and 39 additional cases OK")
    grid=group(q,["model","dataset"])
    need(len(grid)==4 and len(load("quality.csv"))==4,"quality cells")
    for cell in load("quality.csv"):
        m,d=cell["model"],cell["dataset"]
        sub=grid.pop((m,d))
        n=len(sub)
        n_ok=sum(int(x["correct"]) for x in sub)
        need(n=={"GSM":1319,"HE":164}[d],"task coverage")
        for k,v in dict(n=n,correct=n_ok,reused=sum(x["score_source"]=="archived_A1_exact"for x in sub),length=sum(x["stop"]=="length"for x in sub)).items():
            need(int(cell[k])==v,k)
        need(int(cell["reused"])==({"9B":146,"4B":143}[m] if d=="HE" else {"9B":717,"4B":649}[m]),"archive counts")
        for k in ("A1_pct","single104_pct"):need(math.isclose(100*n_ok/n,float(cell[k]),abs_tol=1e-9),"accuracy")
        need(float(cell["match_pct"])==100,"pairing")
        print(m,d,n_ok,n,"%.3f%%"%(100*n_ok/n))
    need(not grid,"all quality groups")
    print("Quality 2,966 pairs fully scored. No model-generated programs run in public recomputation.")
if __name__=="__main__": check()
