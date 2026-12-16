"""Local-only evidence archive generator. Use after two full CPU passes."""
from base import *
import inspect,shutil,zipfile,tempfile,ast,re
assert not PORTABLE
import torch,sklearn,matplotlib
import scan_analysis
def raw(p):return gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes()
def build():
    verification=[]
    for dr,target in [(Z,'data'),(O,'report')]:
        for p in sorted(dr.glob('*')):
            if p.suffix not in ['.csv','.gz','.html','.md']:continue
            q=Z/'check2'/target/p.name
            if p.name in ['sources.csv','rerun.csv']:continue
            assert raw(p)==raw(q),p.name
            verification.append(dict(dataset=target,name=p.name,payload_sha256=hashlib.sha256(raw(p)).hexdigest()))
    assert len(verification)>=37
    write(O/'rerun.csv',verification)
    files=set()
    for d in [U/'src',SRC]:
        files.update(d.glob('*.py'))
    for d in [E/'prefixes',E/'receipts',U/'results/cost1/costs',U/'results/parts0/parts',PROBE]:
        files.update(d.glob('*.json'))
    for name in ['fit/final-controller.json','fit/frozen-selection.json','analysis/dev.npz','analysis/p0-prefix.csv','analysis/prior.done','analysis/p0-reproduction.csv','analysis/fixed.csv','report/development/07_intervals.csv','report/development/price.csv','report/development/loss-total.csv']:
        files.add(U/name)
    for name in ('logit-F1','logit-F12'):files.update((U/'fit'/name).glob('o[0-3].npz'))
    for d in ['finaldiag0','finaldiag1']:files.update((U/'results'/d/'rounds').glob('*:v3:*.json'))
    for name in ['analysis/focus.npz','analysis/selection.npz','analysis/selection-controls.csv','analysis/M1-reference.csv','analysis/focus-excluded.csv','analysis/focus-paths.json','report/selection/T9.csv','panel/metadata.json','panel/input-tokens.json','src/baseCVR.py','src/evalS.py','src/m1R.py','src/datasetR.py']:
        if (R/name).exists():files.add(R/name)
    for name in read(R/'analysis/focus-paths.json').values():
        f=J/name;files.update([f,f.parent.parent/'requests'/f.name])
    files.update((U/'analysis').glob('ablation-*.pairs.csv.gz'))
    files.update((V2/'oof').glob('K15-446-o[0-3]-*.npz'))
    files.update(E.glob('*.json'));files.add(SRC/'protocol.json');files.add(SRC/'run.sh')
    write(O/'sources.csv',[dict(relative_file=str(f.relative_to(ROOT)),sha256=sha(f),bytes=f.stat().st_size) for f in sorted(files)])
    commit='301d07f22ce8330359eb36bf5b6c39caee302049'
    def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
    match={}
    for file in ('predict3','decide3','interval3','refit3','scores3','comparisons3','sweep3','prior3'):
        path=f'deployment_variants/20261215/gdn_mtp_utility_v3/{file}.py'
        match[file]=git('show',f'{commit}:{path}')==(U/'src'/f'{file}.py').read_bytes()
    assert all(match.values())
    manifest=dict(task='Qwen3.5-9B GDN MTP offline prefix diagnosis',published_reference=commit,local_archive_checkout=git('rev-parse','HEAD').decode().strip(),same_source=match,original_gpu=read(E/'manifest.json')['gpu'],original_torch=read(E/'manifest.json')['torch'],new_gpu_jobs=0,model='Qwen3.5-9B',dataset='SPEED-Bench v1.1 low entropy',revision='fa4e669bee2a4393c56aa8ed05a7c667897f9590',numerics='BF16 weights/KV, FP32 GDN ReplaySSM ring 32, complete history, grouped 32 splits',versions=dict(python=platform.python_version(),arch=platform.machine(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),current='local CPU',protocol=protocol,sources=sha(O/'sources.csv'),audit=read(Z/'counts.json'),commands=['bash deployment_variants/20261216/gdn_mtp_oracle_lock/run.sh','python3 -B code/verify_bundle.py','python3 -B code/rebuild.py'],identical_payloads=len(verification))
    dump(O/'manifest.json',manifest)
    temp=Path(tempfile.mkdtemp(dir=Z,prefix='delivery-'))
    code=temp/'code';dest=temp/'results';data=temp/'data';data.mkdir();code.mkdir()
    for path in SRC.iterdir():
        if path.is_file():shutil.copy2(path,code/path.name)
    shutil.copy2(SRC/'README.md',temp/'README.md')
    (code/'archive_oracle.py').write_text('import numpy as np\n'+inspect.getsource(scan_analysis.oracle))
    for g in G:
        x=clock(g);dump(data/f'{g}-cost.json',{k:x[k] for k in ['checks','depth','pieces','group']})
    for p in Z.iterdir():
        if p.is_file() and p.suffix in ('.npz','.csv','.gz','.npy','.json'):shutil.copy2(p,data/p.name)
    (data/'cache').mkdir()
    for f in (Z/'cache').glob('*'):
        if '-logit' not in f.name:shutil.copy2(f,data/'cache'/f.name)
    shutil.copytree(Z/'check2/data/logs',data/'logs')
    shutil.copytree(O,dest,ignore=shutil.ignore_patterns('*.zip','*.DS_Store','SHA256SUMS','*.tmp'))
    chosen=sorted(p for p in temp.rglob('*') if p.is_file())
    for p in chosen:
        if p.suffix in ['.py','.json','.csv','.log','.md','.html']:
            s=p.read_text()
            assert str(ROOT) not in s and not re.search('gpuhome[.]cc|[/]Users/[^/]+/|ghp_[A-Za-z0-9]{12}',s),p.name
    (temp/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(temp)}\n' for p in chosen))
    zipname=O/'GDN_MTP_oracle_lock_20261216.zip'
    with zipfile.ZipFile(zipname,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zf:
        for file in chosen+[temp/'SHA256SUMS']:zf.write(file,'oracle_lock/'+str(file.relative_to(temp)))
    with zipfile.ZipFile(zipname) as zf:
        extracted=temp/'qa';zf.extractall(extracted)
    qdir=extracted/'oracle_lock'
    with open(Z/'logs/bundle.log','w') as f:
        for step in ['verify_bundle','rebuild']:
            subprocess.run([sys.executable,'-B',f'code/{step}.py'],cwd=qdir,stdout=f,stderr=subprocess.STDOUT,check=True)
    (O/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(O)}\n' for p in sorted(O.rglob('*')) if p.is_file() and p.name not in ('SHA256SUMS','.DS_Store')))
    print('PASS',zipname,zipname.stat().st_size,'bytes',len(chosen)+1,'files',len(verification),'identical outputs')
if __name__=='__main__':build()
