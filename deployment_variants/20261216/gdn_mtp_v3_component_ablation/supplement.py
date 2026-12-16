from statistics_v3 import *
def extra():
 rows=[];trans=[];sweep=[];lk=[]
 for j in [-1,0,1,2]:
  for code in ['F1b','F12','F2','H1']:
   for a,b in [(g8,g32),(g32,g8)]:
    q=Rule('S3',code,groupfit=True)
    rec=combine([evaluate(fit(q,a,15^(1<<f),j),I(b,1<<f),choose_price('all',15^(1<<f),j)) for f in range(4)])
    np.savez_compressed(u/'paths'/f'transfer_{a}_{code}_{j}.npz',**rec)
    trans.append(dict(clock=j,src=a,dst=b,feature=code,**metrics(rec)))
  for h in [Rule('S3','F1b'),Rule('D2','F2')]:
   for q in [h,replace(h,first=2),replace(h,first=3),replace(h,low=2),replace(h,cost='C5'),replace(h,cost='C6')]:
    r=oof(q,15,j)
    for g in GG:
     a=by(r,g);b=by(oof(h,15,j),g)
     rows.append(dict(clock=j,group=g,id=q.id(),model=q.mode,first=q.first,low=q.low,cost=q.cost,**metrics(a),**{k:v for k,v in paired(*agg(a['i'],a['n'],a['t']),*agg(b['i'],b['n'],b['t'])).items() if k!='prompts'}))
  for q in [Rule(mode=m,steps=s) for m in ('D1','D2','D3') for s in stepsets]+[replace(d4(v),steps=s) for v in risks for s in stepsets]:
   r=oof(q,15,j)
   for g in GG:sweep.append(dict(clock=j,group=g,id=q.id(),rule=label(q),**metrics(by(r,g))))
  # Inspect use of the first two depths under the realized oracle.
  for g in GG:
   i=I(g);tt=(T if j<0 else H[:,:,j])[i];kk=opt(Y[i],tt)
   best=rate(pick(Y[i],kk),pick(tt,kk))
   lost=np.max(Y[i]-best*tt,1)-np.max((Y[i]-best*tt)[:,2:],1)
   lk.append(dict(clock=j,group=g,oracle_tps=best,k1=int((kk==1).sum()),k2=int((kk==2).sum()),kgt7=int((kk>7).sum()),useful_short=int((lost>1e-8).sum()),gain_tokens=lost.sum()))
 csvout(w/'extra_candidate_cross.csv',rows);csvout(w/'extra_transfer.csv',trans);csvout(w/'extra_gain_steps.csv',sweep);csvout(w/'oracle_short.csv',lk)
if __name__=='__main__':extra()
