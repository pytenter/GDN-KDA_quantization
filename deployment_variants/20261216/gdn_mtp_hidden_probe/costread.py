from audit import *
def quant(row,x,name):
 row.update({name+tag:v for tag,v in zip(['','_p90','_p95'],np.percentile(x,[50,90,95]))})
def main():
 src=I/read(I/'tags.json')['cost'];cases=read(src/'plan.json');expected=read(U/'cost_inputs/shadow.json')
 assert read(src/'complete.json')['passed']
 panel=[];pairs=[];probes=[];allsummary=[];ss=[]
 for case in cases:
  for r in fetch(src,case):
   h=r['hash'];info=expected[h];seq=r['rows']
   assert len(seq)==30
   base=dict(group=case['group'],prompt=case['key'],i=info['i'],prefix=h,m=info['m'],position=r['position'],cache_same=int(info['truth_cache']==r['snapshot']))
   for name in ('linear','mlp'):
    val,ref,act=r['hp'][name];assert abs(val-ref)<.0005
    ss.append(dict(**base,mode=name,error=abs(val-ref),action=act,allocated=r['allocation'],added_peak=r['extra_peak']))
   for rr in seq:
    assert check(rr,info['expected'])
    panel.append(dict(**base,**{k:rr[k] for k in ['rep','mode','k','accepted','wall_ns','gpu_ms','peak_alloc','action']}))
   for rep in range(10):
    a,b,c=[next(x for x in seq if x['rep']==rep and x['mode']==mode) for mode in ('off','linear','mlp')]
    for name,row in [('linear',b),('mlp',c)]:
     pairs.append(dict(**base,mode=name,rep=rep,pre=a['wall_ns']/1000,post=row['wall_ns']/1000,wall_us=(row['wall_ns']-a['wall_ns'])/1000,gpu_us=(row['gpu_ms']-a['gpu_ms'])*1e3,peak_diff=row['peak_alloc']-a['peak_alloc']))
   for part in r['micro']:probes.append(dict(**base,**part))
 for g in glist:
  for d,lo,hi in [('all',1,14),('early',1,3),('middle',4,7),('late',8,14)]+[(str(x),x,x) for x in range(1,15)]:
   for typ,rows,field in [('component',probes,'name'),('matched',pairs,'mode')]:
    for name in sorted({r[field] for r in rows}):
     z=[x for x in rows if x['group']==g and lo<=x['m']<=hi and x[field]==name]
     if not z:continue
     r=dict(group=g,depth=d,part=name,kind=typ,n=len(z),prefixes=len(set(x['prefix'] for x in z)))
     for metric in ['wall_us','gpu_us']+(['pre','post'] if typ=='matched' else []):
      quant(r,[u[metric] for u in z],metric)
     if typ=='matched':
      hkeys=sorted({x['prompt'] for x in z})
      means=np.array([np.median([x['wall_us'] for x in z if x['prompt']==k]) for k in hkeys])
      w=np.random.default_rng(446).integers(0,len(means),(10000,len(means)))
      r['prompt_lo'],r['prompt_hi']=np.percentile(np.median(means[w],1),[2.5,97.5])
     allsummary.append(r)
  print(g,[(x['part'],round(x['wall_us'],2),round(x['wall_us_p95'],2)) for x in allsummary if x['group']==g and x['depth']=='all'])
 for name,vals in [('cost_components',probes),('cost_pairs',pairs),('cost_rounds',panel),('cost_stats',allsummary),('cost_alignment',ss)]:write(O/(name+'.csv'),vals)
if __name__=='__main__':main()
