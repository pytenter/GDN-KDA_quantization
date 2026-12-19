"""Does the historical signal pay for itself? Prior frozen controls, no new fit."""
from statlib import *
def accept(d):
 m=index(d);rows0=rows(d/'replay_prefix.csv')
 sets=group(rows0,lambda r:r['prefix_sha']);assert len(sets)==124
 a=[]
 for p,s in sets.items():
  g={x['method']:x for x in s}
  for name in ('OF1','OF2'):
   x=g[name];q=float(x['utility']);k=int(x['k']);truth=int(g['P3']['L']=='3')
   assert 0<=q<=1
   a.append(dict(key=x['key'],prefix_sha=p,name=name,Y=truth,k=k,q=q,extra=int(g['P3']['N'])-int(g['P2']['N']),take=int(k==3),tp=int(k==3)*truth,fp=int(k==3)*(1-truth),fn=int(k==2)*truth,correct=int((k==3)==bool(truth)),brier=(q-truth)**2,n=1))
   assert a[-1]['extra']==truth
 write(d/'marginal.csv',a);b=group(a,lambda x:x['name']);out=[];scores={}
 for name,rs in b.items():
  v,w=vec(m,rs,'Y','take','tp','fp','fn','correct','brier','n');scores[name]=w
  row=dict(method=name,starts=int(v[7]),real_third=int(v[0]),take=int(v[1]),hit=int(v[2]),wasted=int(v[3]),missed=int(v[4]),action_match_pct=100*v[5]/v[7],brier=v[6]/v[7])
  add_ci(row,'match',100*w[5]/w[7]);out.append(row)
 write(d/'history_signal.csv',out)
 a,b=scores['OF2'],scores['OF1']
 put(d/'history_contrast.json',dict(direction='EF2 minus EF1',action_match_pp=ci(100*(a[5]-b[5])/a[7]),brier=ci((a[6]-b[6])/a[7])))
 print(out)
if __name__=='__main__':accept(Path(sys.argv[1]))
