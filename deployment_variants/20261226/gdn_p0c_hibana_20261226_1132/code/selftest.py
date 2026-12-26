"""No hardware access. All synthetic traces live under TemporaryDirectory."""
from design import *
import subprocess,tempfile,gzip,shutil,random,sys
import hibana,audit,overlay,recompute
def prepare():
    assert __debug__ and sys.version_info>=(3,10)
    assert sha(HERE/'data/dev.csv')=='fed000ab7256805534cccf4b7707eeee8b69044f3bdf602a00685f9e3c066fc1'
    for f in HERE.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    for f in HERE.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
    rng=random.Random(446)
    for n in range(10000):
        q,c=rng.random(),.02+.6*rng.random()
        assert hibana.depth(q,c)==audit.arg(q,c)
    for depth,a in [(7,0),(4,2),(4,4)]:
        z=hibana.HibanaFeedback();z.observe(depth,a)
        assert z.last==[depth,a,a+int(a<depth)] and abs(z.q-(.6+.2*a/z.last[2]))<1e-12
    assert hibana.depth(0,.1)==1 and hibana.depth(1,.1)==15
    if os.environ.get('PREVIOUS'):
        for m in MODELS:
            with tempfile.TemporaryDirectory() as d:
                p=Path(os.environ['PREVIOUS'])/'deploy/P2'/m
                assert sha(p/'frozen.json')==PINS[m]
                shutil.copytree(p/'src',Path(d)/'src')
                overlay.adapt(Path(d),m)
                print('overlay PASS',m,overlay.sha(Path(d)/'src/online3.py'))
def testsite(site,full):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);recompute.HERE=root
        freeze=None;data=[];pairs=[];evidence=[]
        with gzip.open(root/'packets.csv.gz','wt') as p,gzip.open(root/'rounds.csv.gz','wt') as f:
            pw=csv.writer(p);fw=csv.writer(f)
            pw.writerow('job_id packet tokens offset'.split())
            fw.writerow('job_id idx before after k accepted width decisions actions wall_ns sync_ns switch_ns extended feedback_read q c pick_ns flush candidates_hash gdn_ms attn_ms verify_ms draft_ms extend_ms'.split())
            for stage in scope(site):
                for b in grid(site,stage,freeze):
                    backend=b['backend'];ar=backend=='A'
                    buf={'temporal':{'dtype':'torch.float32'}}
                    if backend=='S':buf['intermediate_ssm']={}
                    evidence.append(dict(tag=b['tag'],backend=backend,buffers=buf,dispatch=dict(backend=backend)))
                    for z in b['jobs']:
                        t=z['job_id'];a=z['method'];m=z['model'];unit=z['unit']
                        dt=.032; k=0
                        if not ar:
                            diag=stage=='diag'
                            q=c=''
                            if a in DEPTHS:k=int(a[5:])
                            elif a=='hibana':
                                q=.75;c=freeze[m]['c'];k=hibana.depth(q,c)
                            else:k=3
                            dt=.009+.001*(k-1) if stage=='dev' else (.013 if a==TAU else .016)
                            acts={'hibana':('0',str(k)),TAU:('1 2','-1 3'),'svip-tuned':('1 2 3','-1 -1 3')}.get(a,('',''))
                            fw.writerow([t,0,1,2,k,0,k+1,*acts,1,0,0,0,0,q,c,0,0 if backend=='R' else '',('a'*64 if diag else ''),*([.01]*5 if diag else ['']*5)])
                        dt=round(dt,6)
                        for j in range(2):pw.writerow([t,j,1+j,.001+dt*j])
                        data.append(dict(**z,stop='stop',raw_sha=h(t.encode()),ids_equal=1,input_tokens=2,input_sha256='b'*64,history_sha256='c'*64 if z['turn']==2 else '',output_tokens=2,output_sha256='c'*64,decode_tokens=1,ttft=.001,seconds=.001+dt,decode_seconds=dt,rounds=0 if ar else 1,proposed=k,accepted=0,extra_rounds=0))
                if stage=='dev':
                    freeze=calibrate(site,data)
                    if site=='local':assert abs(freeze['9B']['c']-1/9)<1e-12
        save(root/'run.json',dict(site=site,selection=freeze,bootstrap=B,timings=len(data)))
        save(root/'requests.csv',csvb(data));save(root/'evidence.json',evidence)
        count=collections.Counter(x['stage'] for x in data)
        if site=='sh':
            assert count==dict(qual=408,diag=248,dev=1984,test=1664)
            assert set((x['model'],x['dataset'],x['gpu'],x['backend']) for x in data if x['stage']=='test')==set(itertools.product(MODELS,SPEED,[0,1],'ASR'))
            for m in MODELS:
                for k in [4,5]:
                    test={n:{dd:dict(R=5,S=k) for dd in SPEED} for n in MODELS}
                    assert sum(len(y['jobs']) for y in grid(site,'test',test))==(1152 if k==5 else 1408)
        else:
            assert count==dict(qual=120,dev=256,hqual=60,short=3840,long=640) and all(x['gpu']==0 for x in data)
            for m in MODELS:
                for ds in TASKS:
                    work=[x for x in data if x['model']==m and x['dataset']==ds and x['stage'] in ('long','short') and x['backend']=='R']
                    assert len(set(collections.Counter((x['method'],x['order']) for x in work).values()))==1
        orig=rows(root/'requests.csv')
        dirty=[r.copy() for r in orig];dirty[-1]['output_sha256']='d'*64
        try:recompute.verify_trace(dirty,site,freeze)
        except AssertionError:pass
        else:raise AssertionError('altered output accepted')
        if full:
            shutil.copytree(HERE/'data',root/'data')
            for fn in ['design.py','recompute.py']:shutil.copyfile(HERE/fn,root/fn)
            subprocess.run([sys.executable,'-B','recompute.py','--make'],cwd=root,check=True)
            save(root/'CHECKSUMS.sha256',''.join(sha(p)+'  '+str(p.relative_to(root))+'\n'for p in sorted(root.rglob('*')) if p.is_file()).encode())
            subprocess.run([sys.executable,'-B','recompute.py'],cwd=root,check=True)
            if '--tex' in sys.argv:
                z=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','paper.tex'],cwd=root,stdout=subprocess.PIPE)
                assert z.returncode==0,z.stdout[-1200:]
                print('LaTeX OK',site)
        else:
            diag=recompute.verify_trace(orig,site,freeze)
            c,e=recompute.curve(orig,diag)
            assert len(c)==(120 if site=='sh' else 60)
            rates,results,*_=recompute.comparison(orig,site,freeze,200)
            recompute.render(site,freeze,c,e,rates,results)
        print(site,'PASS synthetic only',dict(count))
if __name__=='__main__':
    prepare()
    import partial_test;partial_test.test()
    for site in ('sh','local'):testsite(site,'--full' in sys.argv)
