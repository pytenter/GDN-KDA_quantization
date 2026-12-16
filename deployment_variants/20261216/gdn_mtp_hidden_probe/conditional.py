from metrics import *
methods=['H0','H1','H2','H3','H4','H5','H6','H8','H9','Hperm','H2tok','H5tok','H2past','H5past','H2pos','Hstat','HN','Hsup']
def conditional():
 out=[];control=[];match=[];res=[];summ=[]
 for g in glist:
  arr=[test(g,r) for r in range(3)];a=arr[0];i=a['i'];m=a['m'];key=K[i];st=a['stage']
  u=a['H0'][:,1];bins=np.digitize(u,edges)
  pred={k:np.mean([q['out_'+k][:,0] for q in arr],0) for k in methods}
  y=arr[0]['y'][:,0]
  for v in range(6):
   sub=bins==v;ys=y[sub];k0=key[sub]
   row=dict(group=g,bin=v,n=sub.sum(),prompts=len(set(k0)),positive=ys.sum(),prevalence=mean(ys),unstable=int(ys.sum()<10 or sub.sum()-ys.sum()<10 or len(set(k0))<8))
   for k,p in pred.items():
    val=ap(ys,p[sub]);row[k]=val
    if k in ('H3','H4','H5','H8','H9','H2tok','H5tok'):
     h=apci(ys,p[sub],pred['H2'][sub],k0,False)
     row.update({k+'_'+name:d for name,d in h.items()})
   out.append(row)
  # No labels used to pick neighbours. Descriptive, OOF. No scaler here is used for learning.
  cols=np.column_stack((u/.03,a['H1'][:,6]/1.,ctx[i]/512,a['H0'][:,4]/.5,a['H0'][:,3]/1.,a['H2'][:,31]/.35,a['H2'][:,-3:]/.5))
  dist=np.linalg.norm(cols[:,None,:]-cols[None,:,:],axis=2)
  base=(m[:,None]==m)&(st[:,None]==st)&(bins[:,None]==bins)&(A['task'][i,None]==A['task'][i])&(abs(u[:,None]-u)<.05)&(dist<=4)
  for name,ix in [('within',key[:,None]==key),('between',key[:,None]!=key)]:
   x,z=np.where(np.triu(base&ix,1));used=set();pairs=[]
   for w in np.argsort(dist[x,z]):
    j,h=x[w],z[w]
    if j in used or h in used:continue
    used.update([j,h]);pairs.append((j,h));match.append(dict(group=g,relation=name,left=i[j],right=i[h],label1=y[j],label2=y[h],distance=dist[j,h],dp=abs(u[j]-u[h]),m=m[j],stage=st[j]))
   for k,p in pred.items():
    ok=[(l,h) if y[l] else (h,l) for l,h in pairs if y[l]!=y[h]]
    v=np.array([p[h]-p[j] for h,j in ok])
    control.append(dict(group=g,relation=name,method=k,pairs=len(pairs),discordant=len(v),rank_acc=mean((v>0)+.5*(v==0)),delta=mean(v)))
  for r,q in enumerate(arr):
   yt=q['y'][:,0];p=q['out_H2'][:,0];adj=q['residual']
   res.append(dict(group=g,rep=r,n=len(y),flips_vs_clock0=sum(yt!=y),residual_corr=np.corrcoef(yt-p,adj)[0,1],base_brier=((yt-p)**2).mean(),adjusted_brier=((yt-(p+adj).clip(0,1))**2).mean(),delta_ap=ap(yt,p+adj)-ap(yt,p)))
  for label,a1,a2 in [('token','H5tok','H2tok'),('past','H5past','H2past'),('position','H2pos','H2'),('token_vs_base','H2tok','H2'),('history_vs_base','H2past','H2'),('rawshuffle','H5','Hperm')]:
   summ.append(dict(group=g,type=label,method=a1,ref=a2,**apci(y,pred[a1],pred[a2],key,False)))
 for name,rows in [('table4',out),('matching',control),('pairs',match),('residual',res),('controls',summ)]:write(O/(name+'.csv'),rows)
if __name__=='__main__':conditional()
