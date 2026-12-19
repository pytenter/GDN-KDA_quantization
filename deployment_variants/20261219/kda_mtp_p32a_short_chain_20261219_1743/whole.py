"""OOF classification of every nonterminal fixed-3 round; no timing extrapolation."""
from features import *
def full(d):
  bank=read(d/'short.json');pr=list(stream(d/'probabilities.jsonl.gz'))
  aa=list(stream(d/'trajectory.jsonl.gz'));meta=rows(d/'inputs.csv')
  assert [q['prefix_sha'] for q in pr]==[q['prefix_sha'] for q in aa]
  allrows=[];p1=[];p3=[];early=[];s1=[];s3=[]
  for b in BANDS:
   boot=Boot(meta,b)
   xs=[x for x in pr if x['band']==b and not x['terminal']]
   ix=boot.indexes(xs);L=np.array([x['L'] for x in xs])
   streak=np.array([x['streak8']==1 for x in aa if x['band']==b and not x['terminal']])
   rho=np.array([bank[str(x['fold'])]['cost'][b]['rho'] for x in xs])
   frac=lambda mask:100*mask.mean() if mask.any() else 0.
   for m in (1,2):
    cost=np.array([bank[str(x['fold'])]['cost'][b]['q'+str(m+1)] for x in xs])
    for group in groups(m):
     q=np.array([x[group+'_'+str(m)] for x in xs])
     g=q>cost
     item=dict(band=b,feature=group,count=len(xs))
     if m==1:
      stop=~g
      prob=boot.dist(ix,stop*(L==1),L==1)
      lo,hi=ci(100*prob)
      miss=stop&(L>=2);lost=miss.sum()
      p1.append(dict(**item,k1_pct=frac(stop),k2_pct=frac(g),L0_stop_pct=frac(stop[L==0]),L1_stop_pct=frac(stop[L==1]),L1_lo=lo,L1_hi=hi,L2plus_stop_pct=frac(stop[L>=2]),L1_stops=(stop&(L==1)).sum(),L1_total=(L==1).sum(),correct=(stop&(L<2)).sum(),wrong=lost,lost_tokens=lost,net_expected_tokens=(stop*cost-miss).sum()))
      conditional=L>0
      auc,dist=boot.auc(ix[conditional],(L[conditional]==1).astype(float),-q[conditional])
      l1,h1=ci(dist)
      s1.append(dict(**item,conditional_n=conditional.sum(),AUC_L1_vs_ge2=auc,lo=l1,hi=h1))
     else:
      hit=g&(L==3);wrong=g&(L<3)
      win=boot.dist(ix,hit,g);lo,hi=ci(100*win) if g.any() else ('','')
      p3.append(dict(**item,added=g.sum(),add_pct=frac(g),win=hit.sum(),win_pct=frac(hit[g]) if g.any() else '',lo=lo,hi=hi,wrong=wrong.sum(),miss=(~g&(L==3)).sum(),recall_pct=frac(g[L==3]),L3_total=(L==3).sum(),net_expected_tokens=(hit-g*cost).sum()))
      if group in ('F0','F2','F3'):
       q0=np.array([x[group+'_early'] for x in xs])
       early_go=q0>cost
       def util(z):return z*((L==3)-cost)
       gain=util(g)-util(early_go)
       lo,hi=ci(boot.dist(ix,gain,np.ones(len(xs))))
       early.append(dict(**item,changed=(g!=early_go).sum(),early_add=early_go.sum(),late_add=g.sum(),early_proxy=util(early_go).sum(),late_proxy=util(g).sum(),delta_tokens_round=gain.mean(),lo=lo,hi=hi,delta_budget_us=(gain/rho).mean()*1e6))
       s3.append(dict(**item,streak_n=streak.sum(),streak_success_rate=(L[streak]==3).mean(),streak_decision=g[streak].mean(),streak_proxy=util(streak).sum(),streak_only_pct=frac(streak)))
  for name,v in [('full_stops',p1),('full_add',p3),('L1_discrimination',s1),('early_vs_late',early),('streak_policy',s3)]:write(d/(name+'.csv'),v)
if __name__=='__main__':full(Path(sys.argv[1]))
