"""Offline checks. Temporary simulated records, no model generation or host code execution."""
from inputs import *
from evaluator import gsm_score,program,INNER
from generate import patch_engine
import argparse,ast,subprocess,shutil,tempfile
import recompute,score
def refuse(fn):
    try:fn()
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError('Expected validation failure')
def main():
    if not __debug__:raise SystemExit('Python assertions required')
    arg=argparse.ArgumentParser()
    arg.add_argument('--engine',type=Path);arg.add_argument('--tex',action='store_true')
    a=arg.parse_args()
    for f in HERE.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    for f in HERE.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
    import check_receipts
    check_receipts.check()
    import check_dual
    check_dual.test()
    data=dataset()
    assert len(data)==1483
    for key,(task,txt,r) in data.items():
        if task=='GSM':assert gsm_score(r['answer'],r)[0]==1
        else:ast.parse(program(r['prompt']+r['canonical_solution'],r))
    compile(INNER,'<sandbox>','exec')
    for pred in ['#### 1,250','answer = 1250.0','15 and then '+chr(92)+'boxed{1250}','$$1,250.00']:
        assert gsm_score(pred,{'answer':'#### 1250'})[0]==1
    assert gsm_score('no number',{'answer':'#### 15'})==(0,'unparsed')
    assert gsm_score('3 then 4',{'answer':'#### 3'})[0]==0
    fence=chr(96)*3
    assert 'hello' not in program('hello\n'+fence+'python\ndef foo(): return 1\n'+fence,{'test':'','entry_point':'foo'})
    for m in MODELS:
        q=list(blocks(m));assert [len(x['jobs']) for x in q]==[1483,1483,2966]
        assert len({j['job_id'] for b in q for j in b['jobs']})==5932
        assert {j['method'] for j in q[-1]['jobs']}=={'fixed5',TAU,'fixed8' if m=='9B' else 'fixed7'}
        assert all(b['gpu']==DEVICE[m] and all(j['limit']==2048 and j['gpu']==DEVICE[m] for j in b['jobs']) for b in q)
        assert q[-1]['ar']==q[1]['tag']!=q[0]['tag']
        assert sum(len(b['jobs']) for b in blocks(m,True))==8
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        if a.engine:
            testfile=tmp/'online3.py';shutil.copyfile(a.engine,testfile)
            patch_engine(testfile)
            assert 'QUALITY_MODEL' in testfile.read_text() and 'capacity=8192' in testfile.read_text()
            print('PASS P0-C engine patch and compile')
        # Populated on temporary storage only. No simulated record enters a real run.
        save(tmp/'protocol.json',dict(test=True))
        for m in MODELS:
            for name in ('frozen','warm'):save(tmp/'deploy'/m/(name+'.json'),{'test':True})
            for b in blocks(m):
                bind(tmp,b);bind(tmp,b)
                plan=tmp/'deploy'/m/'plans'/(b['tag']+'.json')
                assert sha(plan)==plan.with_suffix('.sha').read_text().strip()
        rec=[]
        for m in MODELS:
            for i,(u,(d,txt,r)) in enumerate(data.items()):
                for arm in recompute.ARMS:
                    val=int(i%3!=0) if arm!='A0' else int(i%4!=0)
                    rec.append(dict(model=m,dataset=d,key=u,arm=arm,correct=val,parse='synthetic',gpu=DEVICE[m],limit=OUTPUT_LIMIT,
                        method={'A0':'ar','A1':'ar','Fixed':'fixed'+str(FIXED[m][d]),'TAU40':TAU}[arm],
                        input_sha256=h(u.encode()),output_sha256=h((u+str(val)).encode()),stop='stop',
                        output_tokens=17,decode_tokens=16,decode_seconds=.1,seconds=.15))
        assert len(rec)==11864
        for x in rec[:4]:
            x.update(output_tokens=2048,decode_tokens=2047,stop='length')
        check_dual.merge_test(tmp,rec,data)
        assert recompute.calculate(rec)[0][0]['clipped']==1
        for changes in (dict(limit=1024),dict(gpu=1),dict(output_tokens=2049,decode_tokens=2048),dict(output_tokens=1024,decode_tokens=1023)):
            refuse(lambda:recompute.calculate([dict(rec[0],**changes)]+rec[1:]))
        refuse(lambda:recompute.calculate(rec[1:]))
        refuse(lambda:recompute.calculate(rec+[rec[0]]))
        bad=rec.copy();bad[3]=dict(rec[3],output_sha256='different')
        refuse(lambda:recompute.calculate(bad))
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            score.write_results(tmp,rec,{'test_only':True})
        summary=tmp/'Quality_Dual2048_Results'
        recompute.verify(summary)
        if a.tex:
            p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','paper.tex'],cwd=summary,capture_output=True)
            assert p.returncode==0 and b'Overfull' not in p.stdout,p.stdout[-1200:]
            print('PASS paper layout and pdflatex')
    print('PASS 1319 gold extractions, 164 reference ASTs, 11864 simulated rows, resume, rejection tests and statistics. No CUDA or HumanEval execution.')
if __name__=='__main__':main()
