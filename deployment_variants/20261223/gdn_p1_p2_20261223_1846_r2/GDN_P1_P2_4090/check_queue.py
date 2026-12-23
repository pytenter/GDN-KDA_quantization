"""Read-only queue preflight. Python 3.10+. Run with the repository root as first argument."""
from pathlib import Path
from collections import Counter
import csv,hashlib,io,sys

SOURCE='results/gdn_ablation384_20261223_1607/plan/jobs_384.csv'
def check(b,what):
    if not b:
        raise ValueError(what)
def make(path):
    data=path.read_bytes().replace(b'\r\n',b'\n')
    check(hashlib.sha256(data).hexdigest()=='4f9179d992c3e8e763fcd263dc1ccedf24e14de90e3c4c7cbf99aff3ddafc012','Check source revision')
    prev=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    rows=[]
    for gpu in ('0','1'):
        seq=0
        for mod in ('9B','4B'):
            cases=sorted([r for r in prev if r['gpu']==gpu and r['model']==mod and r['arm']=='M1'],key=lambda r:int(r['order_on_card']))
            check(len(cases)==16,'16 per card per model')
            for c in cases:
                order='ABBA' if int(c['fold'])%2==0 else 'BAAB'
                for pos,s in enumerate(order,1):
                    seq+=1
                    j=dict(job_id=f"gdn256-{mod}-g{gpu}-{seq:03d}-{s}",gpu=gpu,card_sequence=str(seq),model=mod)
                    j.update({k:c[k] for k in ['order_on_card','key','context','entropy','fold']})
                    j.update(order=order,slot=str(pos),repeat=str((pos+1)//2),arm=s)
                    j.update({k:c[k] for k in ['input_tokens','max_new_tokens','input_sha256']})
                    rows.append(j)
    check(len(rows)==len({r['job_id'] for r in rows})==len({(r['model'],r['key'],r['arm'],r['repeat']) for r in rows})==256,'IDs')
    check(Counter(r['gpu'] for r in rows)=={'0':128,'1':128},'card totals')
    bins=Counter((r['model'],r['gpu'],r['context'],r['entropy'],r['order'])for r in rows if r['slot']=='1')
    check(len(bins)==32 and set(bins.values())=={2},'order balance')
    return rows

HERE=Path(__file__).resolve().parent
FILES={'P1':HERE/'jobs_256.csv','P2':HERE/'jobs_p2.csv'}
ROOT=Path(SOURCE).parent.parent
ARMS={'F':'FULL40','S':'STATIC40','C':'NOEXT40','N':'NOLOCK40'}
ORDERS=('FSNC','SCFN','CNSF','NFCS')

def p2(p1):
    rows=[]
    for r in p1:
        if r['slot']!='1':
            continue
        order=ORDERS[int(r['fold'])]
        for pos,letter in enumerate(order,1):
            seq=int(r['card_sequence'])+pos-1
            arm=ARMS[letter]
            rows.append(dict(r,job_id=f"gdnP2-{r['model']}-g{r['gpu']}-{seq:03d}-{arm}",
                             card_sequence=str(seq),slot=str(pos),repeat='1',arm=arm,order=order))
    check(len(rows)==len({r['job_id'] for r in rows})==len({(r['model'],r['key'],r['arm']) for r in rows})==256,'P2 IDs')
    groups=Counter((r['model'],r['gpu'],r['context'],r['entropy'],r['slot'],r['arm']) for r in rows)
    check(len(groups)==256 and set(groups.values())=={1},'P2 slot balance')
    check(len({s[i:i+2] for s in ORDERS for i in range(3)})==12,'Williams first-order balance')
    return rows

def pinned(p,sha):
    b=p.read_bytes().replace(b'\r\n', b'\n')
    check(hashlib.sha256(b).hexdigest()==sha,'Reference drift: '+str(p))
    return b.decode('utf-8-sig')

def preflight(repo):
    import json
    p1=make(repo/SOURCE)
    jobs={'P1':p1,'P2':p2(p1)}
    for phase,rs in jobs.items():
        with FILES[phase].open(encoding='utf-8-sig',newline='') as f:
            check(list(csv.DictReader(f))==rs,phase+' queue mismatch')
        for gpu in ('0','1'):
            check([int(x['card_sequence']) for x in rs if x['gpu']==gpu]==list(range(1,129)),phase+' sequence')
    curves=json.loads(pinned(repo/ROOT/'static_curves.json','19b12a352eaf0bd8897d91f70f4eab9ed75506bc8e44ae4791cf2168a0946980'))['curves']
    cal=json.loads((repo/'results/gdn_mtp_v3_decision_audit_20261217_1031/methods.json').read_text(encoding='utf8'))['calibration']
    for k,v in [('speed8',0.35338789336984755),('speed32',0.3782330900255322)]:
        check(cal[k]['slope']==v,'calibration mismatch')
        s=curves[k]['survival']
        check(len(s)==15 and s==sorted(s,reverse=True) and s[4]>.4>s[5],'STATIC40')
    refs=list(csv.DictReader(io.StringIO(pinned(repo/ROOT/'receipts_384.csv','ce4b2efd120bbaae107dbdcb7e72bfa4327869e7b1de392943fdf9dd48bcadc1'))))
    old={(r['gpu'],r['model'],r['key']):r for r in refs if r['arm']=='M1'}
    check(len(old)==64,'reference coverage')
    for r in p1:
        orig=old[r['gpu'],r['model'],r['key']]
        check(orig['ids_equal']=='1' and all(orig[k]==r[k] for k in ('input_sha256','input_tokens','fold','max_new_tokens','context','entropy')),'reference metadata')
    return jobs,old

if __name__=='__main__':
    preflight(Path(sys.argv[1]))
    print('PASS | P1 256, conditional P2 256 | each phase 128/card | slopes, curves, references and order verified')
