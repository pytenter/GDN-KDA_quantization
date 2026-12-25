"""CPU checks only. Fabricated rows never enter a user run or the final archive."""
from plan import *
from holdout import choose,identity,idhash
from recompute import compute,validate as check,verify_streams,report
from score import public
import tempfile,gzip,copy
def throws(fn):
    try:fn()
    except (AssertionError,ValueError):return
    raise AssertionError('fault was not rejected')
def simulate():
    data=[];rounds=[];packets=[]
    for j in jobs():
        a=j['arm'];k=j['job_id'];n=int(j['unit'][-2:])
        t=(1+n/5+int(j['gpu']))*(.5 if a=='TAU40' else 1)
        r=dict(j,fresh='1',ids_equal='1',input_tokens=str(8000 if j['dataset']=='8K' else 32000),output_tokens='3',
               decode_tokens='2',stop='stop',ttft='1',seconds=str(1+t),decode_seconds=str(t))
        packets.extend([dict(job_id=k,packet=1,n=1,offset=1),dict(job_id=k,packet=2,n=3,offset=1+t)])
        if a!='AR':
            d=int(j['method'][5:]) if a=='Fixed' else (3 if a in ('TAU40','Utility-V3') else 2)
            ms={'Fixed':[],'Utility-V3':[1,3],'SpecDec++':[2]}.get(a,[1,2])
            acts=[u-v for u,v in zip(ms,ms[1:])]+([d]if ms else [])
            hist=[int(h==d)for h in range(1,16)]
            r.update(rounds=1,verify_count=1,non_emitting=0,accepted=1,proposed=d,one_more=int(a=='TAU40'),decisions=len(ms),
                 depth_hist=' '.join(map(str,hist)),feedback_reads=0,wall_ns=500,sync_ns=8,switch_ns=2)
            rounds.append(dict(job_id=k,round=1,k=d,before=1,after=3,width=d+1,accepted=1,graph=1,draft_steps=d-1,
                decisions=' '.join(map(str,ms)),actions=' '.join(map(str,acts)),one_more=int(a=='TAU40'),
                wall_ns=500,wait_ns=8,switch_ns=2,feedback_read=0,forward_ns=100))
        from score import COLUMNS
        data.append({key:str(r.get(key,'')) for key in COLUMNS})
    return data,rounds,packets
def archive():
    return [dict(group=g,task='open_books',category='high_entropy',ok='True',in_band='True',n=str((8000 if g=='speed8' else 32000)+i),
             question_id='q'+g+str(i),source_id='s'+g+str(i),input_sha256=order(g+'i'+str(i)),text_sha256=order(g+'t'+str(i)))
             for g,n in [('speed8',395),('speed32',413)] for i in range(n)]
def main():
    verify()
    for p in PACK.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
    for p in PACK.rglob('*.sh'):subprocess.run(['bash','-n',str(p)],check=True)
    z=archive();cs,tab,_=choose(z,set())
    need(choose(list(reversed(z)),set())[0]==cs,'unstable selection')
    excl={x['source_id']for x in cs.values()}
    need(all(identity(x).isdisjoint(excl) for x in choose(z,excl)[0].values()),'exposure leak')
    throws(lambda:choose(z+z[:1],set()))
    throws(lambda:choose(z[:30],set()))
    a=jobs();a[1]['gpu']='1';throws(lambda:validate(a))
    data,r,p=simulate()
    throws(lambda:check(data[:-1]))
    throws(lambda:check([dict(data[0],ids_equal='0')]+data[1:]))
    with tempfile.TemporaryDirectory()as x:
        d=Path(x)
        for name,seq in (('rounds',r),('packets',p)):
            with gzip.open(d/(name+'.csv.gz'),'wb') as f:f.write(csvbytes(seq))
        need(verify_streams(data,d)==dict(rounds=896,packets=2048),'trace coverage')
        put(d/'seal',b'fixed');put(d/'seal',b'fixed')
        throws(lambda:put(d/'seal',b'changed'))
    t=compute(data)
    e=[r for r in t['effects'] if r['conclusion']!='descriptive']
    need(len(t['rates'])==64 and len(e)==4 and len(t['effects'])==98 and len(t['cards'])==128 and len(t['mechanism'])==28,'tables')
    need(all(abs(x['low98_75']-100)<1e-7 and abs(x['high98_75']-100)<1e-7 for x in e),'known speedup')
    need('2.000×' in report(t).decode(),'render')
    print('PASS CPU only: holdout, exclusions, 1024 jobs, traces, guards, 50000 paired resamples and tables',flush=True)
if __name__=='__main__':main()
