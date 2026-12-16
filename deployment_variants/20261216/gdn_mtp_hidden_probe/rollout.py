from common import *
# A second, rotation-by-rotation operating point, without pooling ranks across clocks.
d=lines(O/'metrics.csv');rows=[]
for g in glist:
 for m in sorted({r['method'] for r in d}):
  z=[r for r in d if r['group']==g and r['method']==m and r['task']=='T1']
  keys=['matched_n','matched_prec','matched_net','m5_net','matched_gain','at_p50_recall','matched_waste_gain','at_time_N','used','time_cap','mae','ap','auc']
  rows.append(dict(group=g,method=m,**{k:np.mean([float(r[k]) for r in z if r[k]]) for k in keys}))
write(O/'operating_points.csv',rows)
