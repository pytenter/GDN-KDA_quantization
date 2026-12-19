"""Private input / output verification. Only aggregate measurements and hashes leave this directory."""
from tables import *
from array import array
import gzip
def H(y):return hashlib.sha256(array('I',y).tobytes()).hexdigest()
def grams(y):
 n=max(0,len(y)-3)
 return 0 if not n else (n-len(set(zip(y,y[1:],y[2:],y[3:]))))/n
def export(base,complete=True):
 meta=paneldata()
 request=[];proof={};diff=[]
 plan=load('online.csv')
 assert len(plan)==len({r['job_id'] for r in plan})==512
 assert len(meta)==len({x['ling_sha256'] for x in meta.values()})==32
 with gzip.GzipFile(str(root/'natural_rounds.jsonl.gz'),'wb',mtime=0) as stream:
  for j in plan:
   key=j['key'];m=j['arm'];rep=int(j['repeat'])
   p=base/'raw'/('r%d-%s-%s.json'%(rep,key,m))
   if not p.with_suffix('.sha').exists() and not complete:continue
   record=read(p.with_suffix('.sha'));assert record['sha']==sha(p)
   x=read(p);assert j==x['job'] and x['cap']==4096
   assert x['input_sha']==meta[key]['ling_sha256'] and x['input_len']==int(meta[key]['ling_tokens'])
   assert x['output_sha']==H(x['ids']) and x['n']==len(x['ids'])<=4096
   t=x['trace'];r=t['rounds'];n=x['n'];first=x['first_n'];reason=x['finish']['type']
   assert n-first==x['decode_n'] and x['decode_ns']==x['total_ns']-x['ttft_ns']
   assert 156895 not in x['ids'][:-1]
   assert (n==4096 and reason=='length') or (reason=='stop' and x['ids'][-1]==156895)
   k=0 if m[0]=='A' else int(m[1:]);L=0;pos=1;folds=0;clip=0
   if not k:assert t['rows']==r==t['graph']==n-1
   else:
    for i,v in enumerate(r):
     assert v['k']==k and v['rows']==v['w']==k+1 and v['fold']==int(m[0]in'BO')
     assert v['before']==pos and 1<=v['N']<=v['logical']==v['L']+1<=k+1
     pos+=v['N'];L+=v['L'];folds+=v['fold']
     clip+=v['logical']-v['N']
     if i<len(r)-1:assert not clip and pos<n
    assert pos==n
   stream.write((json.dumps(dict(job=j['job_id'],AR_regular_steps=r if not k else None,sequence=[{n:v[n] for n in ('k','w','L','N','logical','before','ext_split','ext_w','fold','draft','extend','interval_ns')} for v in r] if k else None),separators=(',',':'))+'\n').encode())
   turns=len(r) if k else r
   proof[rep,key,m]=x['ids']
   request.append(dict(job_id=j['job_id'],key=key,fold=meta[key]['fold'],cell=meta[key]['cell'],seq=j['seq'],route=j['route'],block=j['block'],arm=m,method=j['method'],repeat=rep,k=k,rows=k+1,n=n,first_n=first,decode_n=n-first,measurable=int(first<n and x['decode_ns']>0),ttft_ns=x['ttft_ns'],decode_ns=x['decode_ns'],total_ns=x['total_ns'],rounds=turns,L=L if k else '',N=n-1,folds=folds,logical_clipped=clip,proposed=k*turns if k else '',peak=t['peak'],reserved=t['reserved'],end=reason,repeat4=grams(x['ids']),n_in=x['input_len'],input_sha=x['input_sha'],output_sha=x['output_sha'],signature=x['signature'],receipt_sha=record['sha'],launch=record['dir']))
 if complete:assert len(request)==512 and len(set(x['signature'] for x in request))==1
 for r in request:
  rep,key,m=r['repeat'],r['key'],r['arm']
  for tag,ref in [('A0',(rep,key,'A0')),('A1',(rep,key,'A1')),('B03',(rep,key,'B03')),('rep',(3-rep,key,m))]:
   if ref not in proof:continue
   a,b=proof[ref],proof[rep,key,m];pos=delta(a,b)
   r[tag+'_equal']=int(pos is None)
   if pos:diff.append(dict(job=r['job_id'],compared_to=tag,first=pos,reference_length=len(a),observed_length=len(b)))
 write('natural.csv',request);write('natural_mismatch.csv',diff)
 if complete:
  assert all(r['A1_equal'] and r['rep_equal'] for r in request if r['arm'][0]in'BO')
 return request
if __name__=='__main__':export(Path(sys.argv[1]),'--partial' not in sys.argv)
