from metrics import *
def paths(z,keep):
 out=[]
 for i,act,m,b in zip(z['index'],z['act'],z['actionk'],z['actionstart']):
  if keep[i]<0:continue
  j=1
  while True:
   out.append((i,j,'check'))
   if act[j]>0:break
   j-=act[j]
  assert j==b and act[j]==m
  for d in range(b+1,m+1):out.append((i,d,'fill'))
  out.append((i,m,'stop'))
 return np.asarray(out,object)
def main():
 rec=readvec();out=[];rows=[];weights={}
 for g in glist:
  outfold=[]
  for f in range(4):
   b=15^one(f);z=trainstops(g,b);w=stopped(g,b,one(f),'V3')
   tr,te=[paths(a,rec['pos']) for a in (z,w)];cut=len(tr);ids=np.vstack((tr,te))
   i=ids[:,0].astype(int);m=ids[:,1].astype(int);s=ids[:,2];r=rec['pos'][i];k=np.arange(len(i))
   assert not set(K[i[:cut]])&set(K[i[cut:]])
   diag=rec['v'][r,m];ht=rec['v'][r,0];vv=X[i,m-1];ms=J<=m[:,None];p=np.where(ms,X[i,:,0],0)
   base=np.column_stack((vv,m,ctx[i],p.sum(1)/m,np.where(ms,p,1).min(1),(X[i,:,6]*ms).sum(1),s=='fill',s=='stop'))
   y=(L[i]<m).astype(float)
   # A repeated stop is evaluated independently from the original check.
   d,t0=[orth(x[:cut],16) for x in [diag,ht]]
   weights[g,f]=dict(D=d,T=t0);d=proj(diag,d);t0=proj(ht,t0)
   result=dict(i=i,m=m,s=s,y=y,p=vv[:,0])
   for name,x in dict(base=base,draft=np.c_[base,d],target=np.c_[base,t0],joint=np.c_[base,d,t0],noise=np.c_[base,np.random.default_rng(446).normal(size=(len(i),32))]).items():
    sc=scale(x[:cut]);v=np.c_[std(x,sc),np.ones(len(x))]
    coef=logpred(v[:cut],y[:cut,None],np.ones((cut,1)))
    result[name]=expit(v@coef).ravel();weights[g,f][name]=(sc,coef)
   outfold.append(view(result,slice(cut,None)))
  a=cat(outfold);s=a['s']
  for j in range(len(s)):rows.append(dict(group=g,**{k:h[j] for k,h in a.items()}))
  for tag,q in [('all_stop',s=='stop'),('S3',(s=='stop')&(a['m']==15)),('check',s=='check'),('fill',s=='fill'),('high95',(a['p']>=.95)&(s!='stop'))]:
   for key in ['base','draft','target','joint','noise']:
    if q.any():out.append(dict(group=g,scope=tag,method=key,prompts=len(set(K[a['i'][q]])),**score(a['y'][q],a[key][q])))
 write(O/'risk.csv',out);write(O/'risk_predictions.csv.gz',rows);save(U/'fit'/'risk.pkl',params=weights)
if __name__=='__main__':main()
