"""Complete-block cellwise bootstrap. A prompt carries both passes."""
from tables import *
def summarize(g):
 def s(a):return sum(float(x[a]) for x in g if x[a]!='')
 dec=[v for v in g if int(v['measurable'])]
 def d(a):return sum(float(x[a]) for x in dec)
 r=s('rounds')
 return dict(requests=len(g),prompts=len({v['key'] for v in g}),measurable=len(dec),output=s('n'),seconds=s('total_ns')/1.e9,decode_seconds=d('decode_ns')/1.e9,tok_s=d('decode_n')*1.e9/d('decode_ns') if dec else None,e2e=s('n')*1e9/s('total_ns'),ttft_ms=s('ttft_ns')/len(g)/1e6,total_mean_s=s('total_ns')/len(g)/1e9,rounds=int(r),ms_round=s('decode_ns')/1.e6/r if r and s('first_n')==len(g) else None,N=s('N')/r if r else None,L=s('L')/r if s('proposed') else None,accept=s('L')/s('proposed') if s('proposed') else None,EOS=sum(x['end']=='stop' for x in g),cap=sum(x['end']=='length' for x in g),repeat4=s('repeat4')/len(g),peak_GiB=max(float(x['peak']) for x in g)/2**30,A1_agree=int(s('A1_equal')),consistent=int(s('rep_equal')),first_max=max(int(x['first_n']) for x in g))
def price(g):return summarize(g)['tok_s']
def bootstrap(keys,cells):
 rng=np.random.default_rng(20261218)
 w=np.zeros((10000,len(keys)),float)
 for cell in sorted(set(cells)):
  i=np.where(np.array(cells)==cell)[0]
  w[:,i]=rng.multinomial(len(i),np.ones(len(i))/len(i),size=len(w))
 return w
def pair(a,b,unit='key',strata='cell'):
 x=by(a,lambda r:r[unit]);y=by(b,lambda r:r[unit])
 keys=sorted(x)
 assert keys==sorted(y)
 w=bootstrap(keys,[x[k][0][strata] for k in keys])
 def group(q,i):
  return [sum(float(t[lab]) for t in q[i] if lab not in ('decode_n','decode_ns') or int(t.get('measurable',1))) for lab in ('decode_n','decode_ns','n','total_ns')]
 v=np.asarray([group(x,k)+group(y,k) for k in keys],float)
 res=dict(prompts=len(keys))
 for metric,i in [('decode',0),('e2e',2)]:
  def ratio(g):
   return np.divide(g[...,i]*g[...,i+5],g[...,i+1]*g[...,i+4],where=g[...,i+1]*g[...,i+4]>0,out=np.full(g.shape[:-1],np.nan))
  sample=ratio(w@v);each=ratio(v)
  lo,hi=np.nanpercentile(sample,[2.5,97.5])
  center=float(ratio(v.sum(axis=0)))
  # Two-sided centered paired bootstrap on log ratio, per prompt cluster.
  vals=sample[np.isfinite(sample)]
  p=(1+np.sum(np.abs(np.log(vals/center))>=abs(np.log(center))))/(1+len(vals))
  res.update({metric+'_'+n:z for n,z in dict(ratio=center,lo=lo,hi=hi,win=int((each>1).sum()),median=float(np.nanmedian(each)),usable=int(np.isfinite(each).sum()),p=p).items()})
 return res
def holm(rows):
 tests=sorted([(float(a[m+'_p']),j,m) for j,a in enumerate(rows) for m in ['decode','e2e']])
 prev=0
 for i,(p,j,m) in enumerate(tests):
  prev=max(prev,min(1.,p*(len(tests)-i)))
  rows[j][m+'_holm']=prev
def domains(rows):
 for name in ('8K','32K'):
  yield name,[r for r in rows if r['cell'].startswith(name+'-')]
 yield 'all',rows
 yield from sorted(by(rows,lambda r:r['cell']).items())
def run():
 import gzip
 data=load('natural.csv');stats=[];cv=[];pairs=[];picks=[];jit=[];points=[]
 with gzip.open(root/'natural_rounds.jsonl.gz','rt') as f:
  counters={}
  for line in f:
   d=json.loads(line);r=d['sequence']
   if r is not None:counters[d['job']]=sum(a['L']==0 for a in r)
 for r in data:r['first_reject']=counters.get(r['job_id'],0)
 for length,group in domains(data):
  for rep in ['both','1','2']:
   g=by([r for r in group if rep=='both' or rep==r['repeat']],lambda r:r['arm'])
   z={a:summarize(v) for a,v in sorted(g.items())}
   for a,s in z.items():
    stats.append(dict(length=length,rep=rep,arm=a,**s,first_reject=sum(t['first_reject'] for t in g[a])/s['rounds'] if a!='A1' and s['rounds'] else None,proposed=sum(int(t['proposed']) for t in g[a] if t['proposed']),vs_A1=s['tok_s']/z['A1']['tok_s'],e2e_vs_A1=s['e2e']/z['A1']['e2e']))
   for x,y in [('B02','O02'),('B03','O03')]+[(m,'A1') for m in sorted(g) if m!='A1']:
    if rep=='both':
     row=dict(length=length,arm=x,ref=y,**pair(g[x],g[y]))
     if length in ['8K','32K']:pairs.append(row)
     else:points.append(row)
   for x in ('O02','O03','B02','B03'):
    r=z[x];u=z['A1']
    jit.append(dict(length=length,rep=rep,arm=x,to_A1_ms=1000*(r['decode_seconds']-r['tok_s']*r['decode_seconds']/u['tok_s'])/r['rounds'],e2e_to_A1_ms=1000*(r['seconds']-r['output']/u['e2e'])/r['rounds']))
  if length not in ('8K','32K'):continue
  for metric in ['tok_s','e2e']:
   policy=[];fallback=[];ar=[]
   for f in '0123':
    training={m:summarize(v)[metric] for m,v in by([q for q in group if q['fold']!=f],lambda t:t['arm']).items()}
    best=max(sorted(a for a in training if a.startswith('B')),key=training.get)
    choice=best if training[best]>training['A1'] else 'A1'
    picks.append(dict(length=length,metric=metric,held=f,fixed=best,start=choice))
    for m,out in [(best,policy),(choice,fallback),('A1',ar)]:
     out.extend(q for q in group if q['fold']==f and q['arm']==m)
   for name,selected in [('fixed',policy),('start',fallback)]:
    cv.append(dict(length=length,metric=metric,rule=name,rate=summarize(selected)[metric],**pair(selected,ar)))
 holm(pairs);holm(cv)
 write('T3_pairs.csv',pairs);write('T3_break_even.csv',jit);write('T3_other_pairs.csv',points)
 write('T4_natural.csv',stats);write('T4_oof.csv',cv);write('T4_folds.csv',picks)
if __name__=='__main__':run()
