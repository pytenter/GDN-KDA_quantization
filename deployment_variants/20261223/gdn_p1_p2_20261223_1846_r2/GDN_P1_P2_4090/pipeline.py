"""Two-card phase controller and paired analysis. No model code. See the accompanying Chinese instructions."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from check_queue import FILES, ROOT, check, preflight

MODELS=('9B','4B')
NBOOT=10000
MARGIN_PCT=-0.5
TESTS={'P1':[('B','A')],
       'P2':[('FULL40','STATIC40'),('NOEXT40','NOLOCK40'),
             ('FULL40','NOEXT40'),('FULL40','NOLOCK40')]}
AUDIT_KEYS=('preflight_ok','a1_ok','policy_ok','graph_ok','timing_ok','identity_ok')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def put(path,data):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)

def read_receipts(folder,phase,jobs,refs,protocol):
    rows=[]
    seen=set()
    for gpu in ('0','1'):
        with (folder/f'gpu{gpu}.csv').open(encoding='utf-8-sig',newline='') as f:
            got=list(csv.DictReader(f))
        want=[j for j in jobs if j['gpu']==gpu]
        check(len(want)==len(got)==128,f'{phase} GPU {gpu} coverage')
        for r,j in zip(got,want,strict=True):
            name=j['job_id']
            check(all(r.get(k)==v for k,v in j.items()),name+' job/sequence mismatch')
            check(r['run_id']==folder.parent.name and r['phase']==phase and r['protocol']==protocol,name+' identity')
            check(r['fresh']==r['ids_equal']=='1',name+' freshness or A1 equality')
            check(len(r['raw_sha'])==64 and all(c in '0123456789abcdef' for c in r['raw_sha']) and r['raw_sha'] not in seen,name+' duplicate/invalid raw digest')
            seen.add(r['raw_sha'])
            ref=refs[gpu,r['model'],r['key']]
            check(all(r[k]==ref[k] for k in ('output_sha256','output_tokens','stop','first_tokens','decode_tokens')),name+' output/packet mismatch')
            d,t,f=map(float,(r['decode_seconds'],r['seconds'],r['ttft']))
            check(all(math.isfinite(x) and x>0 for x in (d,t,f)) and t>d and abs(d+f-t)<=1.e-6,name+' timing')
            check(int(r['output_tokens'])==int(r['decode_tokens'])+int(r['first_tokens']) and int(r['decode_tokens'])>0,name+' token accounting')
            rows.append(r)
    return rows

def design(rows):
    strata={}
    for r in rows:
        strata.setdefault((r['gpu'],r['context'],r['entropy']),set()).add(r['key'])
    rng=np.random.Generator(np.random.PCG64(446))
    # Match plan/paired_384.py exactly, including the lexical order of the eight strata.
    multiplicities={k:rng.multinomial(4,[.25]*4,NBOOT) for k in sorted(strata)}
    order=[]
    weights=np.zeros((NBOOT+1,32),dtype=np.float64)
    weights[0]=1
    for g in ('0','1'):
        for ctx in ('8K','32K'):
            for h in ('low','high'):
                keys=sorted(strata[g,ctx,h])
                check(len(keys)==4,'stratum size')
                i=len(order)
                order.extend(keys)
                weights[1:,i:i+4]=multiplicities[g,ctx,h]
    check(len(set(order))==32,'prompt IDs')
    return {key:i for i,key in enumerate(order)},weights.reshape(NBOOT+1,4,8)

def interval(values,alpha):
    return np.quantile(values[1:],[alpha/2,1-alpha/2],method='linear').tolist()

def paired(rows,model,num,den,design_info,metric='decode',subset=None):
    indices,w=design_info
    # arm x 32 prompts x [tokens, seconds]. Repeated measurements stay together.
    a=np.zeros((2,32,2),dtype=np.float64)
    for r in rows:
        if r['model']!=model or r['arm'] not in (num,den):
            continue
        if subset and not subset(r):
            continue
        k,t=('decode_tokens','decode_seconds') if metric=='decode' else ('output_tokens','seconds')
        a[int(r['arm']==den),indices[r['key']]]+=[int(r[k]),float(r[t])]
    check(np.array_equal(a[0,:,0],a[1,:,0]),'mismatched delivered tokens')
    if subset:
        # Only use the original sample for the order and repeat diagnostics.
        w=w[:1]
    total=np.einsum('bci,aciv->bacv',w,a.reshape(2,4,8,2))
    check(np.min(total)>0,'missing paired cell')
    speeds=total[:,:,:,0]/total[:,:,:,1]
    ratios=speeds[:,0,:]/speeds[:,1,:]
    inverse=total[:,1,:,1]/total[:,0,:,1]
    check(np.allclose(ratios,inverse,rtol=1e-12,atol=0),'time-ratio cross-check')
    g=100*np.expm1(np.log(ratios).mean(axis=1))
    if subset:
        return float(g[0])
    def combo(ids):
        return float(100*np.expm1(np.log(ratios[0,ids]).mean()))
    times=a[1,:,1]-a[0,:,1]
    t=total[0].reshape(2,2,2,2).sum(axis=1)
    out=dict(gain_pct=float(g[0]),ci95_pct=interval(g,.05),
             per_card_pct=[combo([0,1]),combo([2,3])],
             per_length_pct=[combo([0,2]),combo([1,3])],
             cell_gain_pct=(100*(ratios[0]-1)).tolist(),
             pooled_tps_8k_32k={num:(t[0,:,0]/t[0,:,1]).tolist(),den:(t[1,:,0]/t[1,:,1]).tolist()},
             prompt_wtl=[int((times>0).sum()),int((times==0).sum()),int((times<0).sum())])
    if num!='B' and (num,den) in TESTS['P2'][:3] and metric=='decode':
        out['bonferroni6_pct']=interval(g,.05/6)
    return out

def analyse(phase,rows):
    d=design(rows)
    report={'phase':phase,'cells':['g0-8K','g0-32K','g1-8K','g1-32K'],
            'seed':446,'bootstrap':NBOOT,'prompts':32,'models':{}}
    for m in MODELS:
        table=report['models'][m]={}
        for u,v in TESTS[phase]:
            item=table[u+'/'+v]={metric:paired(rows,m,u,v,d,metric) for metric in ('decode','e2e')}
            if phase=='P1':
                subsets={'repeat1':lambda r:r['repeat']=='1','repeat2':lambda r:r['repeat']=='2',
                         'AB':lambda r:r['order'][2*int(r['repeat'])-2:2*int(r['repeat'])]=='AB',
                         'BA':lambda r:r['order'][2*int(r['repeat'])-2:2*int(r['repeat'])]=='BA'}
                item['diagnostics_decode_pct']={k:paired(rows,m,u,v,d,subset=f) for k,f in subsets.items()}
    return report

def historical_m1(repo,refs):
    # No old times enter the decision. This branch is exclusively for the historical table.
    with (repo/ROOT/'receipts_384.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        ref=refs[r['gpu'],r['model'],r['key']]
        check(r['fresh']==r['ids_equal']=='1' and all(r[k]==ref[k] for k in
              ('output_tokens','decode_tokens','first_tokens','stop','output_sha256')),'historical identity')
    info=design(rows)
    with (repo/ROOT/'tables/effects_independent.csv').open(encoding='utf-8-sig',newline='') as f:
        old={(r['model'],r['numerator'],r['denominator'],r['metric']):r
             for r in csv.DictReader(f) if r['scope']=='all'}
    result={'source':str(ROOT),'historical_only':True,'models':{}}
    for m in MODELS:
        table=result['models'][m]={}
        for x,y in [('M1','STATIC'),('C500','NOLOCK'),('M1','C500')]:
            item=table[x+'/'+y]={}
            for metric in ('decode','e2e'):
                z=paired(rows,m,x,y,info,metric)
                r=old[m,x,y,metric]
                check(np.allclose([z['gain_pct'],*z['ci95_pct']],
                            [float(r[k]) for k in ('gain_pct','lo95','hi95')],rtol=0,atol=1e-8),
                            'historical effect / interval mismatch')
                check(z['prompt_wtl']==[int(r[k]) for k in ('wins','ties','losses')],'historical WTL')
                if metric=='decode':
                    z['bonferroni8_pct_from_original']=[float(r[k]) for k in ('lo_bonf8','hi_bonf8')]
                item[metric]=z
    return result

def decide(report):
    check(report['phase']=='P1','phase')
    lower={m:report['models'][m]['B/A']['decode']['ci95_pct'][0] for m in MODELS}
    check(all(math.isfinite(v) for v in lower.values()),'invalid CI')
    passed=all(x>MARGIN_PCT for x in lower.values())
    return dict(selected='TAU40' if passed else 'M1',run_p2=passed,lower_pct=lower,margin_pct=MARGIN_PCT)

def launch(args,phase,operation,gpu=None):
    cmd=[sys.executable,'-B',str(args.adapter),operation,'--repo',str(args.repo),'--out',str(args.out),
         '--queue',str(FILES[phase]),'--phase',phase,'--protocol',args.protocol]
    if gpu is not None:
        cmd.extend(['--gpu',str(gpu)])
    log=args.out/phase/(operation+('' if gpu is None else str(gpu))+'.log')
    with log.open('ab') as f:
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)

def phase_run(args,phase,jobs,refs):
    path=args.out/phase
    path.mkdir(exist_ok=True)
    put(args.out/'status.json',dict(state=phase+'_RUNNING',timestamp=time.time()))
    receipt_paths=[path/'gpu0.csv',path/'gpu1.csv']
    stamp=path/'COMPLETE.json'
    def fingerprints():
        return {p.name:sha(p) for p in receipt_paths+[path/'audit.json',path/'stats.json']}
    if not stamp.exists():
        with ThreadPoolExecutor(max_workers=2) as pool:
            workers=[pool.submit(launch,args,phase,'worker',i) for i in (0,1)]
            for f in workers:
                f.result()
        (path/'audit.json').unlink(missing_ok=True)
        launch(args,phase,'audit')
        proof=json.loads((path/'audit.json').read_text())
        check(proof['run_id']==args.out.name and proof['phase']==phase and proof['protocol']==args.protocol,'audit identity')
        check(proof['sha256']=={p.name:sha(p) for p in receipt_paths},'audit receipt digests')
        check(all(proof[k] is True for k in AUDIT_KEYS),'audit did not pass')
        rows=read_receipts(path,phase,jobs[phase],refs,args.protocol)
        result=analyse(phase,rows)
        put(path/'stats.json',result)
        put(stamp,fingerprints())
    else:
        check(json.loads(stamp.read_text())==fingerprints(),phase+' completed files changed')
        result=json.loads((path/'stats.json').read_text())
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','out','adapter'):
        parser.add_argument('--'+k,required=True,type=lambda x:Path(x).resolve())
    parser.add_argument('--protocol',required=True,help='SHA-256 of the frozen run manifest')
    args=parser.parse_args()
    check(len(args.protocol)==64 and all(c in '0123456789abcdef' for c in args.protocol),'protocol digest')
    check(args.adapter.is_file(),'GPU adapter required')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(protocol=args.protocol,run_id=args.out.name,adapter=sha(args.adapter),
                      code=sha(Path(__file__)),queue_code=sha(Path(__file__).with_name('check_queue.py')),
                      queues={k:sha(v) for k,v in FILES.items()},numpy=np.__version__)
        frozen=args.out/'frozen.json'
        if frozen.exists():
            check(json.loads(frozen.read_text())==identity,'run identity changed, do not mix results')
        else:
            check(not any((args.out/k).exists() for k in ('P1','P2','decision.json')),'unbound old work')
            put(frozen,identity)
        stage='P1'
        try:
            jobs,refs=preflight(args.repo)
            first=phase_run(args,'P1',jobs,refs)
            gate=decide(first)
            gate['stats_sha256']=sha(args.out/'P1/stats.json')
            decision=args.out/'decision.json'
            if decision.exists():
                check(json.loads(decision.read_text())==gate,'selection changed')
            else:
                put(decision,gate)
            print(json.dumps(gate),flush=True)
            if gate['run_p2']:
                stage='P2'
                phase_run(args,'P2',jobs,refs)
            else:
                stage='HISTORICAL_M1'
                check(not (args.out/'P2').exists(),'unexpected P2 files')
                put(args.out/'historical_M1.json',historical_m1(args.repo,refs))
            put(args.out/'status.json',dict(state='DONE',selected=gate['selected'],
                                           p2='COMPLETE' if gate['run_p2'] else 'SKIPPED_BY_RULE'))
        except Exception as e:
            put(args.out/'status.json',dict(state={'P1':'UNRESOLVED','P2':'P2_INCOMPLETE',
                                                'HISTORICAL_M1':'HISTORICAL_CHECK_INCOMPLETE'}[stage],
                                           stage=stage,error=str(e)))
            raise

if __name__=='__main__':
    main()
