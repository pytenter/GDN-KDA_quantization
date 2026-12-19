"""CPU-only reproduction from the sanitized export, numpy >=1.24, matplotlib >=3.6."""
import os
for e in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[e]='1'
import numpy as np
import json,csv,sys,collections,math,hashlib,gzip
from pathlib import Path
from statistics import median
from itertools import groupby
N=10000;SEED=20261218
fix=[f'fixed{i}'for i in range(1,16)]
ours='linear11';CV='fixed-cv';opt='fixed-post'
labels={'ar':'A1 AR',**dict(zip(fix,[f'Fixed-{i}' for i in range(1,16)])),CV:'Best Fixed (OOF)',opt:'Best Fixed (post hoc)','svip-tuned':'SVIP','fast':'S-fast','specpp':'SpecDec++','dv':'Draft & Verify','svip-plus':'SVIP+1','v3':'Utility-V3','linear':'C5-00','lean11':'C9-11',ours:'C5-11'}
base=['ar']+fix+['svip-tuned','fast','specpp','dv','svip-plus','v3','linear','lean11',ours]
display=['ar','fixed3','fixed5','fixed6',CV,opt]+base[16:]
cellnames=['Low 8K','Low 32K','High 8K','High 32K']
def read(f):return json.loads(f.read_bytes())
def save(f,o):f.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
def norm(m):return 'fast' if m.startswith('svip-h')else m
def cell(v):return v['entropy'].capitalize()+' '+v['group'][5:]+'K'
def total(rs,x):return sum(r[x]for r in rs)
def mean(rs,x):return total(rs,x)/len(rs)
def rate(rs):return total(rs,'decode_tokens')/total(rs,'decode_seconds')
def pct(num,den):return float(100*(num/den-1))
def write(f,rs):
 assert rs
 fields=list(dict.fromkeys(k for r in rs for k in r))
 with f.open('w',newline='',encoding='utf-8-sig')as h:
  w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rs)
def simple_row(rs):
 y={k:v for k,v in rs.items() if k not in ('profile_ms','torch_allocator','finish')}
 y.update(allocated=rs['torch_allocator'][0],reserved=rs['torch_allocator'][1],stop=rs['finish']['type'])
 return y
def summarize(c,m,rs):
 r=dict(cell=c,method=labels[m],n_prompts=len(rs)//2,n_runs=len(rs),decode_tokens=total(rs,'decode_tokens'),decode_seconds=total(rs,'decode_seconds'),tps=rate(rs),ttft=mean(rs,'ttft'),e2e_tps=total(rs,'output_tokens')/total(rs,'seconds'),mean_tokens=mean(rs,'output_tokens'),dup4_pct=100*mean(rs,'dup4'),eos_pct=100*sum(x['finish']['type']=='stop'for x in rs)/len(rs),cap_pct=100*sum(x['finish']['type']=='length'for x in rs)/len(rs),alloc_peak_mib=max(x['torch_allocator'][0]for x in rs)/2**20,reserved_peak_mib=max(x['torch_allocator'][1]for x in rs)/2**20)
 if m!='ar':
  n=total(rs,'rounds');assert n>0
  r.update(rounds=n,k=total(rs,'proposed')/n,L=total(rs,'accepted')/n,N=total(rs,'committed')/n,decisions=total(rs,'decisions')/n,control_reads_per_1k=total(rs,'reads')/total(rs,'committed')*1000,wall_ms=1000*r['decode_seconds']/n,emission_interval_ms=total(rs,'wall_ns')/n/1e6,read_wait_ms=total(rs,'sync_ns')/n/1e6,non_emitting=total(rs,'non_emitting'))
 else:r['wall_ms']=1000/r['tps']
 return r
def choose(M,fold,w):
 # M shape [questions,15,2] aggregates both physical cards. w shape [draws,questions].
 out=np.empty((len(w),4),np.int16)
 for f in range(4):
  mask=fold!=f
  s=(w[:,mask]@M[mask].reshape(mask.sum(),30)).reshape(-1,15,2)
  assert (s[:,:,1]>0).all()
  out[:,f]=np.argmax(s[:,:,0]/s[:,:,1],axis=1)
 return out
def cvsum(M,fold,weights,which):
 x=np.zeros((len(weights),2))
 for f in range(4):
  mask=fold==f
  s=(weights[:,mask]@M[mask].reshape(mask.sum(),30)).reshape(-1,15,2)
  x+=s[np.arange(len(weights)),which[:,f]]
 return x
def weights(n,subset):
 # Resample the two card records jointly as one unit. Keep subset size fixed.
 rng=np.random.default_rng(SEED)
 w=np.zeros((N,n))
 for mask in (subset,~subset):
  b=int(mask.sum())
  if b:w[:,mask]=rng.multinomial(b,np.full(b,1/b),size=N)
 return w
def compute(c,keys,folds,data,supp=False):
 n=len(keys);methods=['ar','v3',ours] if supp else base
 panel={m:[data[k,m,d]for k in keys for d in [0,1]]for m in methods}
 def matrix(rows):
  return np.array([(r['decode_tokens'],r['decode_seconds'])for r in rows]).reshape(n,2,2).sum(axis=1)
 X={m:matrix(rows)for m,rows in panel.items()}
 if not supp:
  fold=np.asarray([folds[k]['fold']for k in keys],int)
  assert (np.bincount(fold)==8).all()
  F=np.stack([X[m]for m in fix],axis=1)
  chosen=choose(F,fold,np.ones((1,n)))[0]
  best=max(fix,key=lambda m:rate(panel[m]))
  panel[CV]=[data[k,fix[chosen[fold[i]]],d]for i,k in enumerate(keys) for d in [0,1]]
  panel[opt]=panel[best]
  X[CV]=matrix(panel[CV]);X[opt]=X[best]
  for f in range(4):
   for j,m in enumerate(fix):
    z=F[fold!=f,j].sum(axis=0)
    cvrows.append(dict(cell=c,fold=f,k=j+1,train_tps=z[0]/z[1],selected=int(chosen[f]==j),posthoc=int(m==best)))
 for m in panel:
  v=summarize(c,m,panel[m]);v.update(vs_fixed3_pct=None if supp else pct(v['tps'],rate(panel['fixed3'])),vs_ar_pct=pct(v['tps'],rate(panel['ar'])))
  if supp:T4.append(v)
  else:
   if m in fix:T2.append(dict(v,depth=fix.index(m)+1))
   if m in display:T3.append(v)
   if m not in (CV,opt):detail.append(v)
 for tag,flag in [('all',lambda x:True),('eos',lambda x:x['finish']['type']=='stop'),('cap',lambda x:x['finish']['type']=='length'),('lowrep',lambda x:x['dup4']<=.10),('highrep',lambda x:x['dup4']>.10)]:
  use=np.array([all(flag(data[k,'ar',d])for d in (0,1))for k in keys])
  if not use.any():
   empty.append(dict(cell=c,subset=tag,n=0))
   continue
  w=weights(n,use);W=w*use[None,:]
  if not supp:
   picked=choose(F,fold,w)
   cv0=cvsum(F,fold,np.ones((1,n)),chosen[None,:])[0]
   assert np.allclose(cv0,X[CV].sum(0))
   if tag=='all':
    for f in range(4):
     for i,num in enumerate(np.bincount(picked[:,f],minlength=15)):
      distribution.append(dict(cell=c,fold=f,k=i+1,count=int(num),fraction=num/N))
  boot={}
  for m in panel:
   J=cvsum(F,fold,W,picked)if m==CV else W@X[m]
   boot[m]=J[:,0]/J[:,1]
  comparisons=[(ours,m)for m in panel if m not in (ours,opt)]
  if not supp:comparisons += [('lean11','v3'),('v3',CV),('v3','fixed3'),('lean11',CV),('linear','fixed3'),('lean11','fixed3'),('fast','svip-tuned')]
  for a,b in comparisons:
   x,y=X[a][use],X[b][use]
   tx,ty=x.sum(0),y.sum(0)
   ax=tx[0]/tx[1];by=ty[0]/ty[1]
   ds=(boot[a]/boot[b]-1)*100
   l,h=np.percentile(ds,[2.5,97.5])
   per=100*((x[:,0]/x[:,1])/(y[:,0]/y[:,1])-1)
   saved=ty[1]-tx[1];all_saved=X[b][:,1].sum()-X[a][:,1].sum()
   result=dict(cell=c,candidate=labels[a],control=labels[b],subset=tag,n=len(x),candidate_tps=ax,base_tps=by,gain_pct=pct(ax,by),lower_pct=l,upper_pct=h,wins=int((per>0).sum()),ties=int((per==0).sum()),median_pct=median(per),saved_s=saved,total_saved_s=all_saved,share_pct=100*saved/all_saved if abs(all_saved)>1e-9 else None)
   if tag=='all':
    T5.append(result)
    for i,k in enumerate(keys):
     paired.append(dict(cell=c,candidate=labels[a],control=labels[b],key=k,fold=folds[k]['fold'],control_method=panel[b][2*i]['method'],candidate_tokens=x[i,0],candidate_s=x[i,1],control_tokens=y[i,0],control_s=y[i,1],gain_pct=per[i],saved_s=y[i,1]-x[i,1]))
   if a==ours and b in ('fixed3',CV,'ar','v3','linear','lean11','fast','svip-plus','specpp','dv','svip-tuned'):T6.append(result)
def check_local(public):
 for line in (public/'SHA256SUMS').read_text().splitlines():
  h,path=line.split('  ',1)
  assert hashlib.sha256((public/path).read_bytes()).hexdigest()==h
 for stage,n in [('qual',100),('formal',7168),('profile',192)]:
  q=public/stage;rs=read(q/'receipts.json');assert len(rs)==n
  idx={(r['key'],r['method'],r['device'],r['repeat']):r for r in rs}
  assert len(idx)==n
  total_rounds=0;measured=set()
  with gzip.open(q/'kln.jsonl.gz','rt')as f:
   for line in f:
    k,m,d,rep,rows=json.loads(line);u=(k,m,d,rep)
    assert u not in measured;measured.add(u);r=idx[u]
    sums=[sum(v)for v in zip(*rows)]
    assert len(rows)==r['rounds']
    if rows:
     assert sums[:4]==[r['proposed'],r['accepted'],r['output_tokens']-1,r['decisions']]
     assert r['reads']==sums[3]+sums[4] and sums[5:]==[r['wall_ns'],r['sync_ns']]
     assert all(1<=n<=l+1<=a+1<=16 for a,l,n,*rest in rows)
    total_rounds+=len(rows)
  assert len(measured)==sum(x[1]!='ar'for x in idx)
  assert total_rounds==read(q/'independent.json')['rounds']
  assert all(abs(r['seconds']-r['ttft']-r['decode_seconds'])<1e-7 and r['decode_tokens']==r['output_tokens']-r['first_tokens']for r in rs)
  print('independent local audit',stage,len(rs),total_rounds)
T1=[];T2=[];T3=[];T4=[];T5=[];T6=[];T7=[];cvrows=[];distribution=[];paired=[];empty=[];detail=[]
def stages(folds,profile):
 grouped=collections.defaultdict(list)
 for r in profile:grouped[cell(folds[r['key']]),norm(r['method'])].append(r)
 for (c,m),rs in grouped.items():
  assert len(rs)==2
  j=total(rs,'rounds')
  def ms(*st):return sum(r['profile_ms'].get(t,0)for r in rs for t in st)/j
  draft=ms('draft_total','draft_graph');ctrl=ms('feature','predict')
  T7.append(dict(cell=c,method=labels[m],gpu=rs[0]['device'],n=2,rounds=j,verify_ms=ms('target_verify'),draft_inclusive_ms=draft,draft_proposal_ms=ms('seed','draft_segment','draft_graph'),extend_ms=ms('draft_extend'),ctrl_gpu_ms=ctrl,features_ms=ms('feature'),decision_gpu_ms=ms('predict'),sync_host_ms=total(rs,'sync_ns')/j/1e6,span_gpu_ms=ms('span'),draft_other_ms=draft-ms('seed','draft_segment','draft_graph')-ctrl))
def figures(out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
 fig,ax=plt.subplots(2,2,sharex=True,figsize=(10,6),layout='constrained')
 palette=['#007885','#C35630','#454589','#947134']
 for a,c,col in zip(ax.flat,cellnames,palette):
  ys=[x['tps'] for x in sorted([t for t in T2 if t['cell']==c],key=lambda t:t['depth'])]
  a.plot(range(1,16),ys,'o-',lw=1.8,ms=4,color=col,label='Native fixed depth')
  for m,style,ink in [(CV,'--','#444953'),(ours,'-.','#a51e49')]:
   v=next(t['tps']for t in T3 if t['cell']==c and t['method']==labels[m]);a.axhline(v,ls=style,color=ink,lw=1.5,label=labels[m])
  a.grid(alpha=.15);a.set_title(c,loc='left',weight='bold');a.set_xticks(range(1,16,2))
 ax[0,0].legend(fontsize=8);fig.supylabel('Decode throughput (tokens/s)');fig.supxlabel('Proposed draft tokens per round')
 fig.savefig(out/'fixed.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
 for a,c in zip(ax.flat,cellnames):
  which=['fixed3','v3','linear','lean11',ours];names=[labels[m]for m in which]
  bottom=np.zeros(len(names))
  for key,label,col in zip(['verify_ms','draft_proposal_ms','extend_ms','ctrl_gpu_ms'],['Target verification','Draft proposals','Draft extension','Controller events'],palette):
   vals=[next(t[key]for t in T7 if t['method']==name and t['cell']==c)for name in names]
   a.barh(names,vals,left=bottom,label=label,color=col,height=.7);bottom+=np.array(vals)
  a.set_title(c,loc='left',weight='bold');a.grid(axis='x',alpha=.2)
 fig.supxlabel('CUDA event intervals (ms/round), separate diagnostics, excludes unattributed gaps')
 fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False,fontsize=9)
 fig.savefig(out/'stages.png',dpi=180);plt.close(fig)
def analyse(public,out):
 check_local(public);out.mkdir(exist_ok=True,parents=True)
 formal=public/'formal';folds=read(formal/'folds.json')
 rows=read(formal/'receipts.json')
 data={(r['key'],norm(r['method']),r['device']):r for r in rows}
 assert len(data)==7168 and collections.Counter(r['device']for r in rows)=={0:3584,1:3584}
 a0=read(formal/'a0.json');cross=read(formal/'cross.json');a1=read(formal/'a1.json')
 assert len(cross)==3584 and len(a1)==6656
 for k,v in folds.items():
  for d in [0,1]:
   ref=data[k,'ar',d]
   for m in (base if v['panel']=='main' else ['ar','v3',ours]):
    x=data[k,m,d]
    assert x['repeat']==d^v['first_gpu'] and x['input_sha256']==v['input_sha256']==ref['input_sha256']
    if m!='ar':
     assert (x['a1']=='equal')==all(x[n]==ref[n]for n in ['output_tokens','finish','output_sha256','eos_position'])
    assert (x['output_sha256']==data[k,m,d^1]['output_sha256'])==next(y['status'] in ('equal','finish')for y in cross if y['key']==k and y['method']==x['method'])
 stages(folds,read(public/'profile/receipts.json'))
 for c in cellnames:
  for panel in ['main','supp']:
   keys=sorted(k for k,v in folds.items() if cell(v)==c and v['panel']==panel)
   if not keys:continue
   A=[v for v in a1 if v['key']in keys];U=[v for v in cross if v['key']in keys];B=[v for v in a0 if v['key']in keys]
   orig={(x['key'],x['device'])for x in B}
   T1.append(dict(cell=c,panel=panel,questions=len(keys),min_input=min(folds[k]['length']for k in keys),max_input=max(folds[k]['length']for k in keys),requests=len(A)+2*len(keys),exact_a1=sum(v['status']=='equal' for v in A),a1_comparisons=len(A),cross_equal=sum(v['status']=='equal'for v in U),cross=len(U),a0_matched_device=len(orig),a0_diff=len({(v['key'],v['device'])for v in B if v['status']!='equal'})))
   if panel=='main':compute(c,keys,folds,data)
  if c.startswith('Low'):
   keys=sorted(k for k,v in folds.items()if cell(v)==c)
   assert len(keys)==96;compute(c+' (96)',keys,folds,data,True)
 delta=[]
 for ent in ['Low','High']:
  for m in display:
   v,w=[next(y for y in T3 if y['cell']==ent+suffix and y['method']==labels[m])for suffix in [' 8K',' 32K']]
   t0,t1=v['wall_ms'],w['wall_ms']
   n0,n1=v['tps']*t0/1e3,w['tps']*t1/1e3
   a=500*(n0+n1)*(1/t1-1/t0);b=500*(n1-n0)*(1/t0+1/t1)
   assert math.isclose(a+b,w['tps']-v['tps'],abs_tol=1.e-9)
   delta.append(dict(entropy=ent,method=labels[m],tps_change=a+b,round_effect_tps=a,commit_effect_tps=b,round_ms8=t0,round_ms32=t1,N8=n0,N32=n1))
 crosschecks=[]
 for c in cellnames:
  for m in ['v3','lean11']:
   v=next(v for v in T5 if v['cell']==c and v['control']==labels[m] and v['candidate']==labels[ours])
   decision='noninferior' if v['lower_pct']>-1 else 'inferior'if v['upper_pct']<-1 else 'insufficient'
   crosschecks.append(dict(v,criterion=decision))
 accept=all(r['criterion']=='noninferior'for r in crosschecks) and not read(formal/'errors.json')
 save(out/'decision.json',dict(freeze=accept,tests=crosschecks,empty=empty,seed=SEED,n_boot=N))
 A=[simple_row(r) for r in rows]
 for name,results in [('T1_integrity',T1),('T2_fixed',T2),('T3_methods',T3),('T4_low96',T4),('T5_paired',T5),('T6_subgroups',T6),('T7_stages',T7),('folds',cvrows),('cv_bootstrap',distribution),('length_change',delta),('per_question',paired),('cases',A),('all_methods',detail),('a0',a0),('a1',a1),('cross',cross)]:
  write(out/(name+'.csv'),results)
 figures(out)
 print('complete',len(rows),'freeze',accept)
if __name__=='__main__':analyse(Path(sys.argv[1]),Path(sys.argv[2]))
