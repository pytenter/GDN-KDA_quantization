"""CPU checks only. No server launch, prompts, weights or benchmark data required."""
from plan import *
from runtime.code.window_policy import Policy, METHODS
from runtime.code.tracecheck import Replay
import random,copy,os,sys,tempfile,shutil,textwrap
import recompute as calc
def fails(f):
 try:f()
 except (ValueError,AssertionError,KeyError):return
 raise RuntimeError('invalid control passed')
def test_policy():
 rng=random.Random(446)
 for m in METHODS:
  for series in range(6):
   c=Policy(m);replay=Replay(m);obs=None
   for i in range(341):
    k=c.pick()
    if not i:need(k==(2 if m=='owo' else 1),'request reset')
    n=0 if series==0 else k if series==1 else rng.randrange(k+1)
    replay.check(k,n,obs)
    ns=9000000+k*1000000+rng.randint(0,500000) if series!=3 else 10000000
    c.observe(k,n,ns);obs=[k,n,ns]
   if m=='ucbspec':need(replay.c[:15]==list(range(1,16)),'initial')
   if m=='ucb4':need(replay.c[:4]==[1,2,3,4] and max(replay.c)==4,'small arm set')
 control=Policy('owo')
 for k,a,t in [(2,2,10000000),(5,2,13000000)]:
  need(control.pick()==k,'cold')
  control.observe(k,a,t)
 # four successes and one rejection (not four successes out of seven).
 need(control.pick()==max(range(1,16),key=lambda k:sum(.8**j for j in range(k+1))/(8+k)),'censoring')
 fails(lambda:Replay('owo').check(3,0,None))
 fails(lambda:Replay('ucbspec').check(1,0,[2,0,1]))
 fails(lambda:Policy('owo').observe(2,3,1))
def fixture():
 # Identical artificial token counts and known clock ratios. Never accepted as private receipts.
 p=jobs();data=[]
 for j in p:
  a=name(j['method']);dur=2. if a=='ar' else 1.
  k=int(j['method'][5:]) if a=='fixed' else 2 if a in (calc.OUR,'specpp','owo') else 1
  cnt=int(a!='ar');hist=[0]*15;hist[k-1]=cnt
  x=dict(j,output_tokens='3',decode_tokens='2',input_tokens='42',fresh='1',ids_equal='1',stop='stop',seconds=str(dur+1),ttft='1',decode_seconds=str(dur))
  x.update({n:'' for n in 'rounds verify_count non_emitting proposed accepted decisions feedback_reads one_more wall_ns sync_ns switch_ns depth_hist'.split()})
  if cnt:x.update(rounds='1',sync_ns='0',switch_ns='0',wall_ns='1',one_more='0',verify_count='1',non_emitting='0',decisions=str(int(a!='fixed')),feedback_reads='0',proposed=str(k),accepted='1',depth_hist=' '.join(map(str,hist)))
  data.append(x)
 return data

def test_summary():
 p=jobs();data=fixture()
 calc.validate(data,p,ARMS)
 fails(lambda:calc.validate(data[:-1],p,ARMS))
 fails(lambda:calc.validate(data+[data[0]],p,ARMS))
 for k,v in [('ids_equal','0'),('dataset','BAD'),('stop','length'),('max_new_tokens','1024')]:
  z=data.copy();z[-1]=dict(data[-1]);z[-1][k]=v
  fails(lambda:calc.validate(z,p,ARMS))
 z=data.copy();i=next(i for i,j in enumerate(z) if j['method']=='ucb4')
 z[i]=dict(z[i],proposed='5',depth_hist='0 0 0 0 1 '+'0 '*10)
 fails(lambda:calc.validate(z,p,ARMS))
 r=calc.summarize(data,ARMS,64)
 need('2.000 (2.000×)'in r['REPORT.md'].decode() and 'BanditSpec-4' not in r['main_decode_9B.tex'].decode() and 'BanditSpec-4' in r['supp_decode_4B.tex'].decode(),'tables')
 need(len(list(csv.DictReader(io.StringIO(r['rates.csv'].decode()))))==180,'rate coverage')
 # Card 0 runs twice as slowly, check paired geometric mean, not pooled ratio.
 for x in data:
  if x['gpu']=='0' and x['method']==calc.OUR and x['dataset']=='MT':x.update(decode_seconds='2',seconds='3')
 res=calc.summarize(data,ARMS,64)
 vals=list(csv.DictReader(io.StringIO(res['macro.csv'].decode())))
 for v in vals:
  if v['arm']==calc.OUR and v['metric']=='decode':need(abs(float(v['paired_xAR'])-2**.875)<1e-10,'macro weighting')

def dispatch_preflight(text):
 # Exercise the actual inserted branch with immediate and delayed scheduler feedback.
 from types import SimpleNamespace
 from time import perf_counter_ns
 a=text.index('        dep=maximum\n        if method.startswith("fixed"):')
 b=text.index('        elif method=="hibana":',a)
 fragment=compile(textwrap.dedent(text[a:b]),'<patch>','exec')
 for method in METHODS:
  r=Replay(method);rid='test-'+method
  ctx=dict(window_methods=METHODS,method=method,maximum=15,Policy=Policy,req=SimpleNamespace(rid=rid),windows={},window_pending={},scalar=int,perf_counter_ns=perf_counter_ns)
  for i in range(56):
   row=dict(actions=[],decisions=[])
   ctx.update(record=row,start=perf_counter_ns())
   exec(fragment,ctx)
   k=ctx['dep'];a=(2*i)%(k+1)
   assert row['actions']==[k] and row['decisions']==[0]
   assert row.get('feedback_read',0)==int(i%2==1)
   r.check(k,a,row['observed'])
   ctx['window_pending'][rid]=(k,[a+1],ctx['window_start'],None if i%2==0 else a)
def patch_preflight():
 if not os.getenv('PREVIOUS'):return
 sys.path.insert(0,str(PACK/'runtime/code'))
 from build import adapt
 for m in MODELS:
  with tempfile.TemporaryDirectory()as wd:
   w=Path(wd);(w/'src').mkdir()
   p=Path(os.environ['PREVIOUS'])/'deploy/P2'/m/'src'
   for f in ('online3','reference','live','v3_segments'):shutil.copyfile(Path(p)/(f+'.py'),w/'src'/(f+'.py'))
   adapt(w,m)
   if os.getenv('GDN_COMPACT','0')=='1':
    need('pieces=[(a,a+1) for a in range(M-1)]' in (w/'src/v3_segments.py').read_text(),'capture list')
   text=(w/'src/online3.py').read_text()
   dispatch_preflight(text)
   need('controller.observe(last_k,accepted_n,dt)' in text and 'window_pending.pop(rid,None)' in text and 'window_methods' in text,'patched engine')
if __name__=='__main__':
 need(__debug__,'activate assertions')
 for f in PACK.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
 for f in PACK.rglob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
 verify();test_policy();test_summary();patch_preflight()
 print('PASS CPU policy replay, paired jobs, tamper tests, summary, signatures when PREVIOUS is set. No GPU timings.')
