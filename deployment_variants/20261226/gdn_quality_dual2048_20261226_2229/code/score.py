"""Private scoring. Requires generated records, never model weights or GPU access."""
from inputs import *
from evaluator import Sandbox,gsm_score,program
import argparse,zipfile,shutil,subprocess
import recompute
def read_answers(root,questions):
    receipt=rd(root/'GENERATION_OK.json')
    src=root/'private/predictions.jsonl'
    assert receipt['mapping']==DEVICE and receipt['limit']==OUTPUT_LIMIT and receipt['counts']=={'9B':5932,'4B':5932}
    assert receipt['rows']==11864 and receipt['checked_spec']==5932
    assert receipt['package']==sha(HERE/'CHECKSUMS.sha256') and sha(src)==receipt['predictions']
    groups=collections.defaultdict(dict)
    for line in src.open(encoding='utf8'):
        r=json.loads(line);k=r['key'];m=r['model'];d=r['dataset'];a=r['arm']
        assert r['limit']==OUTPUT_LIMIT and r['gpu']==DEVICE[m]
        assert m in MODELS and d==questions[k][0] and a in recompute.ARMS
        assert h(r['text'].encode())==r['text_hash'] and r['method']=={'A0':'ar','A1':'ar','Fixed':'fixed'+str(FIXED[m][d]),'TAU40':TAU}[a]
        assert a not in groups[m,k]
        groups[m,k][a]=r
    assert len(groups)==len(questions)*len(MODELS)
    for g in groups.values():
        assert set(g)==set(recompute.ARMS) and len({r['input_sha256'] for r in g.values()})==1
        for a in ('Fixed','TAU40'):
            for field in ('text_hash','output_sha256','output_tokens','stop'):
                assert g[a][field]==g['A1'][field]
    return groups
def subset(g,questions,d,sandbox=None,cache=None):
    records=[]
    for m in MODELS:
        for unit,(task,_,r) in questions.items():
            if task!=d:continue
            for arm in recompute.ARMS:
                x=g[m,unit][arm]
                if d=='GSM':ok,status=gsm_score(x['text'],r)
                else:
                    status=cached(sandbox,cache,unit,program(x['text'],r))
                    ok=int(status=='passed')
                records.append({**{k:v for k,v in x.items() if k not in ('text','text_hash')},'correct':ok,'parse':status})
    return records
def cached(sandbox,cache,unit,source):
    sig=h(raw([HE,sha(HERE/'evaluator.py'),unit,sandbox.image,source]))
    path=cache/(sig+'.json')
    if not path.exists():
        status=sandbox.run(source)
        save(path,dict(key=sig,status=status))
        n=len(list(cache.glob('*.json')))
        if n%25==0:print('HumanEval isolated executions',n,flush=True)
    obj=rd(path)
    assert obj['key']==sig and obj['status'] in ('passed','failed','syntax','runtime','empty','timeout')
    return obj['status']
def sanity(questions,box,cache):
    for k,(d,_,r) in questions.items():
        if d=='HE':
            src=program(r['prompt']+r['canonical_solution'],r)
            assert cached(box,cache,k,src)=='passed',('HumanEval reference failed',k)
    print('All 164 HumanEval reference programs passed in isolated containers.',flush=True)
def write_results(root,records,metadata):
    dest=root/'Quality_Dual2048_Results';dest.mkdir(exist_ok=True)
    files=recompute.render(*recompute.calculate(records))
    files.update({'scores.csv':recompute.csvbytes(records),'metadata.json':raw(metadata),
                  'recompute.py':(HERE/'recompute.py').read_bytes()})
    for k,v in files.items():save(dest/k,v)
    save(dest/'CHECKSUMS.sha256',''.join(h(v)+'  '+k+'\n' for k,v in sorted(files.items())).encode())
    recompute.verify(dest)
    out=root/'Quality_Dual2048_Results.zip'
    if not out.exists():
        tmp=out.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for k in sorted([*files,'CHECKSUMS.sha256']):z.write(dest/k,dest.name+'/'+k)
        tmp.replace(out)
    with zipfile.ZipFile(out) as z:
        assert set(z.namelist())=={dest.name+'/'+k for k in [*files,'CHECKSUMS.sha256']}
        for f in z.namelist():assert h(z.read(f))==sha(root/f)
    receipt=dict(verified=True,archive=out.name,sha256=sha(out),timings=len(records),distinct_questions=1483,checked_spec=5932)
    receipt.update(mapping=DEVICE,limit=OUTPUT_LIMIT)
    save(root/'QUALITY_DONE.json',receipt)
    print(receipt)
def main():
    if not __debug__:raise SystemExit('Python assertions required')
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--runtime',choices=['docker','podman'],default=os.getenv('QUALITY_RUNTIME','docker'))
    ap.add_argument('--image',default=os.getenv('QUALITY_IMAGE','python:3.11-slim'))
    ap.add_argument('--gsm-only',action='store_true');ap.add_argument('--check-sandbox',action='store_true')
    args=ap.parse_args();root=args.run.resolve()
    assert root.is_dir()
    questions=dataset()
    cache=root/'private/he_scores'
    if not args.check_sandbox:
        g=read_answers(root,questions)
        records=subset(g,questions,'GSM')
        stats,pairs=recompute.calculate(records,('GSM',))
        save(root/'GSM8K_summary.csv',recompute.csvbytes(stats))
        save(root/'GSM8K_paired.csv',recompute.csvbytes(pairs))
        print('GSM8K scoring OK. HumanEval still pending.')
        if args.gsm_only:return
    box=Sandbox(args.runtime,args.image)
    sanity(questions,box,cache)
    if args.check_sandbox:return
    records+=subset(g,questions,'HE',box,cache)
    meta=dict(generation=rd(root/'GENERATION_OK.json'),image=box.image,backend=args.runtime,bootstrap=50000,
              gsm=GSM,he=HE,canonical_tests=164,cap=OUTPUT_LIMIT,mapping=DEVICE,context=CONTEXT,thinking=False,seed=1,BS=1,TP=1,
              revision='7627b313068bf1ca9ef1d60461238eaf2c0cf191',tau=0.4,
              note='Private engine audits token equality. Public release contains digests and binary scores only.')
    write_results(root,records,meta)
if __name__=='__main__':main()
