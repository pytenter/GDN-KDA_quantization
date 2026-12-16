"""Post-hoc veto-only ceilings. These policies read future acceptance labels."""
from evaluate import paired
from learn import *
output=[]
for g in glist:
 h=cat([load(R/f'pred-V3-{g}-{rep}.npz') for rep in range(3)])
 i=h['id'];w=paired(i);m=h['m'];l=L[i]
 strong='static' if g=='speed8' else 'noearly'
 for k in ['M5','M1','M3','M7']:
  y=h[k+'__y'];z=h[k+'__sec'];extra=h[k+'__k']>m;charge=h[k+'__fore']+fees[g][1]*h[k+'__new']
  for kind,mask in [('observed',np.zeros_like(extra)),('already_wrong',l<m),('nothing_left',l<=m),('positive_after_price',y-h['orig_y']<=h['rho']*(z-h['orig_sec']-charge))]:
   veto=extra&mask;assert (y[veto]==h['orig_y'][veto]).all() or kind=='positive_after_price'
   b=dict(y=np.where(veto,h['orig_y'],y),sec=np.where(veto,h['orig_sec']+charge,z))
   sp=rate(b['y'],b['sec']);s0=rate(h[strong+'__y'],h[strong+'__sec'])
   output.append(dict(group=g,method=k,mode=kind,reference=strong,tps=sp,without_judgement=rate(b['y'],b['sec']-charge),avoided=veto.sum()/3,extra_remaining=(extra&~mask).sum()/3,increment=sp-rate(y,z),shortfall3pct=s0*1.03-sp,**w(b,dict(y=h[strong+'__y'],sec=h[strong+'__sec']))))
  # Preserve the M5 bill. Counterfactuals can only replace specified actions with O5.
  o=h['O5__k'];op=o>m
  for kind,mask in [('fix_length_only',extra&op),('rescue_only',~extra&op),('rescue_and_length',op),('all_three',op|extra)]:
   y1=np.where(mask,h['O5__y'],y);z1=np.where(mask,h['O5__sec'],z)
   sp=rate(y1,z1)
   output.append(dict(group=g,method=k,mode=kind,reference=strong,tps=sp,without_judgement=rate(y1,z1-charge),replaced=(mask&(h[k+'__k']!=o)).sum()/3,extra_remaining=(np.where(mask,o,h[k+'__k'])>m).sum()/3,increment=sp-rate(y,z),shortfall3pct=s0*1.03-sp,**w(dict(y=y1,sec=z1),dict(y=h[strong+'__y'],sec=h[strong+'__sec']))))
write(O/'veto.csv',output)
