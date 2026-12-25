"""Private checks, no model loading. Only allowlisted scalar fields leave the run tree."""
from plan import *
import sys,zipfile,shutil,tempfile
from recompute import validate as validate_data,compute,encode,report,verify_public,verify_streams
def check_records(d):
    a=rd(d/'audit_raw.json');pr=rd(d/'protocol.json')
    need(a['run_id']==d.name and a['protocol']==digest(d/'protocol.json') and a['physical']==1024,'audit identity')
    need(all(a[k] is True for k in ('a1_ok','identity_ok','timing_ok','policy_ok','coverage_ok','graph_ok')),'raw audit')
    need(pr['run_id']==d.name and pr['base']==BASE and pr['inputs']==rd(d/'queue.json'),'protocol')
    need(pr['sampler']==dict(max_tokens=4096,seed=1,temperature=0,top_k=1,thinking=False,eos='natural'),'sampler')
    for f,h in pr['files'].items():need(digest(d/f)==h,f)
    need(not list((d/'deploy').glob('*/out/*/*.divergence.json')),'unresolved divergence')
    need(len(rd(d/'checks/qualification.json'))==4,'qualification')
    data=[]
    for i in '01':
        f=f'gpu{i}.csv'
        need(a['sha256'][f]==digest(d/f),'changed ledger')
        part=csvread(d/f);need(len(part)==512,'card coverage');data.extend(part)
    validate_data(data)
    table=csvread(d/'selection.csv');p={x['unit']:x for x in table}
    need(len(p)==len(table)==64==len({x['fingerprint']for x in table}),'held-out inputs')
    need(len(set(x['raw_sha']for x in data))==1024,'duplicated receipt')
    refs={}
    for x,j in zip(data,jobs(),strict=True):
        need(all(x[k]==v for k,v in j.items()) and x['run_id']==d.name and x['protocol']==a['protocol'],'wrong job')
        u=x['unit'];need(x['input_sha256']==p[u]['fingerprint'] and x['input_tokens']==p[u]['length'],'input drift')
        ref=refs.setdefault((x['model'],u),x)
        need(ref['arm']=='AR' and ref['output_sha256']==x['output_sha256'] and x['history_sha256']=='','AR output')
        f=d/'deploy'/x['model']/'out'/('run'+x['stage']+x['gpu'])
        name='early:'+band(u)+':'+u+':'+x['method']+':0.json'
        need(digest(f/'requests'/name)==x['raw_sha'],'stale receipt')
        if x['stage']=='SD':need(digest(f/'rounds'/name)==x['rounds_sha256'],'round hash')
    c=a['counts']
    need(len(refs)==c['A1']==128 and c['requests']==1024 and c['output_tokens']==sum(int(x['output_tokens']) for x in data),'audit totals')
    return data
COLUMNS=('job_id model dataset gpu unit stratum position arm method fresh ids_equal input_tokens output_tokens decode_tokens stop ttft seconds decode_seconds '
         'rounds verify_count non_emitting proposed accepted decisions feedback_reads one_more wall_ns sync_ns switch_ns depth_hist').split()
PREFIX='SPEED_TAU40_Results'
def public(rows):return [{k:x[k]for k in COLUMNS}for x in rows]
def publish(d,data):
    counts=verify_streams(data,d/'public');audit=rd(d/'audit_raw.json')
    need(all(audit['counts'][k]==v for k,v in counts.items()),'stream audit')
    tbl=compute(data)
    pr=rd(d/'protocol.json')
    design=dict(source=BASE,archive=rd(PACK/'data/partition.json')['holdout'],revision=rd(PACK/'data/partition.json')['revision'],
        private_seal=digest(d/'seal.json'),queue=digest(d/'jobs.csv'),protocol=digest(d/'protocol.json'),
        scope='SPEED-Bench high_entropy/open_books only',exclusions=rd(d/'history.json')['counts'],arms=ARMS,
        prompt_count=64,requests=len(data),ar=128,speculative=896,sampler=pr['sampler'],settings=pr['path'],
        gpu='2 x RTX 4090, independent TP1',versions={k:v for k,v in pr['runtime'].items()if k in ['numpy','sglang','torch','triton','transformers']},
        controllers={m:pr['models'][m]['config']for m in MODELS},selection='seed 446, 8 per length quartile per band split 4:4',
        primary='TAU40/Fixed decode, four simultaneous contrasts, 50000 subject resamples, 98.75% percentile per contrast',
        counts=counts)
    out=d/'tables'
    for f,b in [('REPORT.md',report(tbl)),('design.json',raw(design)),('requests.csv',csvbytes(data)),('recompute.py',(PACK/'recompute.py').read_bytes()),
                ('fixed_dev.csv',(PACK/'data/fixed_dev.csv').read_bytes()),('jobs.csv',(PACK/'jobs.csv').read_bytes())]+[(k+'.csv',encode(v))for k,v in tbl.items()]:put(out/f,b)
    names=['REPORT.md','design.json','recompute.py','fixed_dev.csv','requests.csv','jobs.csv']+[k+'.csv'for k in tbl]
    for f in ('packets.csv.gz','rounds.csv.gz'):
        if not (out/f).exists():os.link(d/'public'/f,out/f)
        need(digest(out/f)==digest(d/'public'/f),f);names.append(f)
    manifest=''.join(f'{digest(out/f)}  {f}\n'for f in sorted(names))
    put(out/'CHECKSUMS.sha256',manifest.encode());names.append('CHECKSUMS.sha256')
    verify_public(out)
    dst=d/(PREFIX+'.zip')
    if not dst.exists():
        tmp=dst.with_suffix('.partial')
        with zipfile.ZipFile(tmp,'w',allowZip64=True)as z:
            for f in sorted(names):z.write(out/f,PREFIX+'/'+f,compress_type=zipfile.ZIP_STORED if f.endswith('gz') else zipfile.ZIP_DEFLATED)
        os.replace(tmp,dst)
    with zipfile.ZipFile(dst)as z:
        need(sorted(z.namelist())==sorted(PREFIX+'/'+f for f in names),'export allowlist')
        for f in names:need(sha(z.read(PREFIX+'/'+f))==digest(out/f),'bad archive')
    print('Verified',dst,flush=True)
def finish(d):
    need(rd(d/'COMPLETED.json')==dict(audit=digest(d/'audit_raw.json'),scope='speed',requests=1024),'completion record')
    publish(d,public(check_records(d)))
def verify_done(d):
    done=rd(d/'DONE.json')
    need(done==dict(requests=1024,ar=128,speculative=896,bundle=digest(d/(PREFIX+'.zip')),models=2,verified=True,report=digest(d/'tables/REPORT.md')),'batch integrity')
    finish(d)
if __name__=='__main__':
    verify();verify_done(Path(sys.argv[1]).resolve())
