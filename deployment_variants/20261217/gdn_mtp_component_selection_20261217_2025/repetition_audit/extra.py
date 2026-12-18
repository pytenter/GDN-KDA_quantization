from initial import *
import numpy as np
def load(f):return list(csv.DictReader((Q/(f+'.csv')).open()))
blocks=[];pair=[];exam=[]
for g in ['speed8','speed32']:
 for m in ['svip-plus','ar','lean','fixed3']:
  v=[x for x in load('deltas') if x['group']==g and x['b']==m]
  for code in [None,0,1,2,3]:
   z=[x for x in v if code is None or int(x['ab_cap'])==code]
   if len(z)==0:continue
   delta=[float(x['delta'])for x in z]
   a=dict(group=g,comparator=m,scope={None:'all',0:'both EOS',1:'only C9-11 capped',2:'only comparator capped',3:'both capped'}[code],questions=len(z),higher=sum(d>0 for d in delta),pp=100*statistics.mean(delta),contribution_pp=100*sum(delta)/len(v))
   for col in ('common_delta','first256_delta','first1024_delta'):a[col]=100*statistics.mean(float(x[col])for x in z)
   blocks.append(a)
  z=np.array([[100*float(x[j])for j in ('delta','common_delta')] for x in v])
  ci=np.percentile(z[np.random.default_rng(446).integers(0,len(z),(10000,len(z)))].mean(axis=1),[2.5,97.5],axis=0)
  pair.append(dict(group=g,comparator=m,delta=z[:,0].mean(),low=ci[0,0],high=ci[1,0],equal_length_delta=z[:,1].mean(),equal_low=ci[0,1],equal_high=ci[1,1],first_diff_n=sum(int(x['first'])!=0 for x in v),median_first=statistics.median(int(x['first'])for x in v if int(x['first']))))
 for key in sorted(k for k,t in fold.items()if t['group']==g):
  for m in ['lean11','ar','svip-plus']:
   t,r=rec(g,key,m)
   dist={};matched=False
   for i in range(len(t)-127):
    w=tuple(t[i:i+128])
    if w in dist:
     exam.append(dict(group=g,key=key,arm=m,first_match=dist[w]+1,repeat_from=i+1,gap=i-dist[w],length=len(t)))
     matched=True;break
    dist[w]=i
   if not matched:exam.append(dict(group=g,key=key,arm=m,first_match=None,repeat_from=None,gap=None,length=len(t)))
save('strata',blocks);save('intervals',pair);save('loops',exam)
