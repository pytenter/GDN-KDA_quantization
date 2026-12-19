"""Complete-block cellwise bootstrap. A prompt carries both passes."""
from tables import *
def summarize(g):
 def s(a):return sum(float(x[a]) for x in g if x[a]!='')
 dec=[v for v in g if int(v['measurable'])]
 def d(a):return sum(float(x[a]) for x in dec)
 r=s('rounds')
 return dict(requests=len(g),prompts=len({v['key'] for v in g}),measurable=len(dec),output=s('n'),seconds=s('total_ns')/1.e9,decode_seconds=d('decode_ns')/1.e9,tok_s=d('decode_n')*1.e9/d('decode_ns') if dec else None,e2e=s('n')*1e9/s('total_ns'),ttft_ms=s('ttft_ns')/len(g)/1e6,total_mean_s=s('total_ns')/len(g)/1e9,rounds=int(r),ms_round=s('decode_ns')/1.e6/r if r and s('first_n')==len(g) else None,N=s('N')/r if r else None,L=s('L')/r if s('proposed') else None,accept=s('L')/s('proposed') if s('proposed') else None,EOS=sum(x['end']=='stop' for x in g),cap=sum(x['end']=='length' for x in g),repeat4=s('repeat4')/len(g),peak_GiB=max(float(x['peak']) for x in g)/2**30,A1_agree=int(s('A1_equal')),A0_agree=int(s('A0_equal')),consistent=int(s('rep_equal')),first_max=max(int(x['first_n']) for x in g))
def price(g):return summarize(g)['tok_s']
def paired(g,ref,w):
 x=by(g,lambda r:r['key']);y=by(ref,lambda r:r['key'])
 keys=sorted(set(x)&set(y))
 a=np.array([[sum(float(r[k]) for r in v[z]) for k in ('decode_n','decode_ns','n','total_ns') for v in [x,y]] for z in keys])
 q=w@a
 def r(v,i):return v[:,i]*v[:,i+3]/(v[:,i+1]*v[:,i+2])
 p=r(a,0);b=r(q,0);e=r(q,4)
 return dict(lo=quantile(b)[0],hi=quantile(b)[1],prompt_median=np.median(p),faster=int((p>1).sum()),n_keys=len(keys),e2e_lo=quantile(e)[0],e2e_hi=quantile(e)[1])
def run():
 data=load('natural.csv');cells=by(data,lambda r:r['cell'])
 rng=np.random.default_rng(20261218);t=[];ci=[];best=[];hold=[];opt=[];sensitivity=[]
 for c,g in [*sorted(cells.items()),('all',data)]:
  methods=by(g,lambda r:r['method']);v={m:summarize(x) for m,x in methods.items()}
  keys=sorted({a['key'] for a in g})
  w=np.zeros((10000,len(keys)),np.float64)
  for vv in by(keys,lambda key:next(a['cell'] for a in g if a['key']==key)).values():
   w[:,[keys.index(z) for z in vv]]=rng.multinomial(len(vv),np.ones(len(vv))/len(vv),size=len(w))
  for m in sorted(methods):
   row=dict(cell=c,method=m,k=int(m[1:]) if m[0]!='A' else 0,**v[m])
   t.append(row)
   for ref in ('A1','B03','N3'):
    if ref not in methods:continue
    a=v[m]['tok_s']/v[ref]['tok_s']
    row['vs_'+ref]=a;row['e2e_vs_'+ref]=v[m]['e2e']/v[ref]['e2e']
    ci.append(dict(cell=c,method=m,ref=ref,ratio=a,**paired(methods[m],methods[ref],w)))
   for cond,sub in [('eos',lambda r:r['end']=='stop'),('cap',lambda r:r['end']=='length'),('rep4_under_50',lambda r:float(r['repeat4'])<.5)]:
    subset=[a for a in methods[m] if sub(a)]
    if subset:sensitivity.append(dict(cell=c,method=m,condition=cond,**summarize(subset)))
  typ=sorted(m for m in methods if m.startswith('B'))
  if not typ:continue
  win=max(typ,key=lambda m:v[m]['tok_s'])
  picks=[];per=[];foldopt=[]
  for q in keys:
   local={m:[x for x in methods[m] if x['key']==q] for m in typ}
   if not all(local.values()):continue
   z=max(typ,key=lambda m:price(local[m]))
   per.extend(local[z]);opt.append(dict(cell=c,key=q,k=int(z[1:]),speed=price(local[z])))
  for f in range(4):
   train={m:[x for x in methods[m] if int(x['fold'])!=f] for m in typ}
   pick=max(typ,key=lambda m:price(train[m]))
   test=[x for x in methods[pick] if int(x['fold'])==f];picks+=test;foldopt.append(pick)
   hold.append(dict(cell=c,test_fold=f,selected=pick,train_speed=price(train[pick]),test_speed=price(test)))
  info=dict(cell=c,best=win,tok_s=v[win]['tok_s'],vs_B03=v[win]['tok_s']/v['B03']['tok_s'],cv_tok_s=price(picks),cv_choices=foldopt,request_oracle=price(per))
  for offset,l in [(-1,'prev'),(1,'next')]:
   q='B%02d'%(int(win[1:])+offset)
   if q in typ:info[l]=q;info[l+'_gain']=price(methods[win])/price(methods[q])-1
  best.append(info)
 write('T2.csv',(r for r in t if r['method'] in ('A0','A1','N3','B03')))
 write('T3.csv',t);write('T3_paired.csv',ci);write('T3_best.csv',best);write('T3_cv.csv',hold)
 write('T3_sensitivity.csv',sensitivity);write('natural_per_request_oracle.csv',opt)
 write('T3_equal_weight.csv', [dict(method=m,mean_speed=np.mean([r['tok_s'] for r in g]),mean_vs_A1=np.mean([r['vs_A1'] for r in g]),mean_vs_B03=np.mean([r['vs_B03'] for r in g])) for m,g in by([r for r in t if r['cell']!='all'],lambda r:r['method']).items()])
if __name__=='__main__':run()
