"""Recheck the sealed private receipts and the deliverable after completion, CPU only."""
from design import *
from prepare_run import bind
import audit,sys,tempfile,subprocess,zipfile
def verify(root):
    assert __debug__ and sys.flags.optimize==0
    done=rd(root/'DONE.json');z=root/'DraftLatch_P0_Results.zip'
    assert done['verified'] and sha(z)==done['zip_sha256'] and done['file']==z.name
    env=rd(root/'protocol.json')
    assert env['package']==sha(HERE/'CHECKSUMS.sha256') and env['run']==root.name
    subprocess.run(['sha256sum','--quiet','-c','CHECKSUMS.sha256'],cwd=HERE,check=True)
    assert env['jobs']==sha(root/'jobs.csv')==h(csvb(list(inventory(env['dev_source']=='collect'))))
    assert sha(root/'refit.json')==(root/'refit.sha256').read_text().strip()
    out=[]
    for m in MODELS:
        w=root/'deploy'/m
        assert env['models'][m]['pack']==sha(w/'engine.sha256')
        subprocess.run(['sha256sum','--quiet','-c','engine.sha256'],cwd=w,check=True)
    for stage in (['collect'] if env['dev_source']=='collect' else [])+['qual','main','cost','profile']:
        for m,g in itertools.product((['9B'] if stage=='collect' else MODELS),[0,1]):
            for _,a in phases(stage):
                lab=tag(stage,g,a)
                fp=root/'deploy'/m/'plans'/(lab+'.json')
                assert fp.is_file() and fp.with_suffix('.sha').is_file()
                block=audit.check(root,m,g,stage,a,env,bind(root,m,stage,g,a))
                sig=rd(root/'checks'/(m+'_'+lab+'.json'))
                assert sig==dict(n=len(block),digest=h(raw(block)),manifest=sha(root/'deploy'/m/'out'/lab/'manifest.json'))
                if stage!='collect':out+=block
    assert env['routing']==done['routing']==PHYSICAL
    assert collections.Counter((x['gpu'],x['model']) for x in out)=={(0,'9B'):1812,(1,'4B'):1812}
    assert collections.Counter(x['stage'] for x in out)==dict(qual=264,main=2176,cost=1056,profile=128)
    assert sum(x['stage']=='main' and x['arm']=='ar' for x in out)==128
    assert len(out)==3624 and done['extra_collection']==64*(env['dev_source']=='collect')
    with tempfile.TemporaryDirectory(dir=root,prefix='verify_') as d:
        with zipfile.ZipFile(z) as f:
            assert f.testzip() is None
            assert all(i.filename.startswith('DraftLatch_P0_Results/') and '..' not in Path(i.filename).parts for i in f.infolist())
            f.extractall(d)
        p=Path(d)/'DraftLatch_P0_Results'
        assert (p/'requests.csv').read_bytes()==csvb(out)
        assert sha(p/'REPORT.zh.md')==sha(root/'REPORT.zh.md')
        assert rd(p/'run_info.json')['protocol']==sha(root/'protocol.json')
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=p,check=True)
        subprocess.run([sys.executable,'-B','score.py'],cwd=p,check=True)
    print('PASS private receipts and result archive',sha(z),z)
if __name__=='__main__':verify(Path(sys.argv[1]).resolve())

