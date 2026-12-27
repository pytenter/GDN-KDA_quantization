"""CPU invariants only. All generated fixtures are in memory or an ephemeral directory."""
from logic_d import *
from queue_d import plan,ordered
import ast,copy,tempfile,subprocess,sys
import recompute_d as score
from archive_d import csvb
def check():
    for f in Path(__file__).resolve().parent.glob('*.py'):ast.parse(f.read_text())
    for b in range(1,14):
        for n in [256,104]:
            l=groups(n,b);assert [i for z in l for i in z['indices']]==list(range(n))
            assert abs(sum(2*z['gpu']-1 for z in l))<=1
            for i in range(2):
                assert jobs('test' if n==256 else 'dev',b,i,1)==jobs('test' if n==256 else 'dev',b,i,0)[::-1]
        for r in range(3):assert ordered(0,r,'SR')==ordered(1,r,'SR')[::-1]
    assert [len(j['indices']) for j in groups(256,13)]==[13]*19+[9]
    for m in range(1,15):
        for k in range(m,16):
            assert ((k<=m+1) == (k in (m,m+1)))
    # End-to-end trace validator. Mixed depths, permuted requests, unequal commits, then a one-row tail.
    def req(i):
        return dict(id=i,stop='length',first=1,tokens=list(range(6)),sha=digest(list(range(6))),verify=2 if i==0 else 3)
    def rnd(ids,slots,k,accepted,delta,prior):
        width=max(k);p=next(v for v in (3,7,11,15) if v>=width)
        return dict(indices=ids,slots=slots,k=k,physical=p,accepted=accepted,before=prior,delivered=delta,
          graph_b=len(ids),query_rows=(p+1)*len(ids),ms={},masked=True,proposal_width=width,commit_calls=1,
          judged=[[15]*(q-2)+[q] for q in k],draft_graph=True,extend_graph=True)
    r=dict(limit=6,batch=2,backend='S',k='tau',requests=[req(0),req(1)],cut_ns=30,wall_ns=170,decode_n=10,decode_ns=140,
         packets=[[0,1,25],[1,1,30],[0,6,100],[1,6,160]],rounds=[
           rnd([0,1],[2,5],[2,5],[2,0],[3,1],[1,1]),
           rnd([1,0],[5,2],[2,3],[1,1],[2,2],[2,4]),
           rnd([1],[5],[2],[1],[2],[4])])
    assert check_trace(r)['mixed_k']==2
    for name,val in [('slots',[2,2]),('accepted',[3,0]),('query_rows',6),('commit_calls',2),('masked',False),('judged',[[3],[2,3,3,3]])]:
        bad=copy.deepcopy(r);bad['rounds'][0][name]=val
        try:check_trace(bad)
        except AssertionError:pass
        else:raise AssertionError('undetected '+name)
    # Check independent aggregation, bootstrap and freezing on synthetic integer fixtures. Never saved in a run.
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        rows=[];reqs=[];b=13
        for stage,size,reps in [('dev',104,1),('test',256,3)]:
            for j in groups(size,b):
                n=len(j['indices'])
                for a,t in [('A0',4),('R3',1),('S3',2),('Stau',3),('Rtau',2)]:
                    for r in range(reps):
                        common=dict(model='fixture',B=b,stage=stage,arm=a,rep=r,group=j['group'],gpu=j['gpu'])
                        for ix in j['indices']:reqs.append(dict(**common,output=256,delivered=255,stop='length',accepted=0,
                            proposed=0,rounds=255,index=ix,source=str(ix),input_hash=str(ix),output_hash=str(ix)))
                        rows.append(dict(**common,initial=n,decode_n=n*255,decode_ns=t*10**9,wall_ns=t*10**9+10,total_n=n*256,
                            emissions=255*n,accepted=0,proposed=0,active_rounds=255*n,hardware_rounds=255,full=255,
                            mixed_k=0,graph_rows=255*n,padding=0,valid_rows=255*n,alive={n:255},schedule={n:255},
                            proposal_padding=0,sync_ns=0,switch_ns=0,peak_allocated=0))
        for fn,y in [('batches.csv.gz',rows),('requests.csv.gz',reqs),('capacity.csv',[{'state':'pass','model':'fixture'}])]:
            receipt(d/fn,csvb(y))
        receipt(d/'freeze.json',dict(targets=[13],scan={'13':{a:dict(best=3,n_and_ns={'3':[104*255,t*10**9*8]}) for a,t in [('S',2),('R',1)]}}))
        score.here=d
        sys.argv.append('--write');score.main();sys.argv.remove('--write');score.main()
        import render_d,shutil
        text=render_d.paper(d)
        if shutil.which('pdflatex'):
            (d/'paper.tex').write_text(text)
            q=subprocess.run(['pdflatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','paper.tex'],cwd=d,capture_output=True)
            assert not q.returncode and b'Overfull' not in q.stdout,q.stdout[-600:]
        effects=score.read('effects.csv')
        assert all(float(e['low'])==float(e['high'])==100. for e in effects if e['contrast']=='R3/S3' and e['metric']=='decode')
        assert all(abs(float(e['delta'])+25)<1e-6 for e in effects if 'interaction' in e['contrast'] and e['metric']=='decode')
    print('CPU unit tests passed. Synthetic fixtures discarded. No GPU evidence.')
if __name__=='__main__':check()

