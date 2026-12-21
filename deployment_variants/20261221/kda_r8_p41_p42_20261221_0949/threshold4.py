"""Post-hoc diagnosis only. No parameters are changed or sent to the workers."""
from math4 import *
def explain(p):
 models=read(D/'frozen/models.json')
 panel=read(D/'frozen/panel.json')
 train=read(D/'frozen/train.json')
 out=[];err=[]
 for b in BANDS:
  for tag in ('C1','C3'):
   vals=[]
   for f,v in models[tag].items():
    a=v['heads']['2'];prices=v['cost'][b];charge=prices['charge'];cost=charge[3]-charge[2]
    # Upper bound on the fourth logistic output over the full square, before cummin.
    w=np.asarray(a['w']);mu=np.asarray(a['mean']);sd=np.asarray(a['std'])
    assert (sd>0).all() and (w[:,:4]>0).all()
    assert np.allclose(np.diff(charge),cost,rtol=1e-9) and cost>0
    high=np.clip((1-mu)/sd,-12,12)@w+np.asarray(a['b'])
    upper=float(1/(1+np.exp(-min(high[:4]))))
    assert abs(upper-predict([1,1],v['heads'],2)[3])<1e-6
    batch=[r for r in panel if r['band']==b and r['key'] in v['train']]
    actual_price=prices['rho']*np.mean([np.mean(r['ns'][3])-np.mean(r['ns'][2]) for r in batch])*1e-9
    out.append(dict(band=b,method=tag,fold=f,seen=2,upper4=upper,fee4=cost,cannot_reach4=int(upper<cost),
     sample_3to4_fee=actual_price,upper4_minus_fee=upper-cost,all_positive=True))
    for r in panel:
     if r['band']!=b or str(r['fold'])!=f:continue
     k,a=actions(r['prob'],v,b)
     if k<3:continue
     q=predict(r['prob'],v['heads'],2)
     vals.append((float(q[3]),int(r['L']>=4),k,int(q[3]>cost)))
   err.append(dict(band=b,method=tag,n=len(vals),pred4=st.mean(r[0] for r in vals),max4=max(r[0] for r in vals),
     actual4=st.mean(r[1] for r in vals),actual4_count=sum(r[1] for r in vals),chose4=sum(r[2]>=4 for r in vals),
     reached_fee=sum(r[3] for r in vals),train_frequency=sum(x['L']>=4 for x in train)/len(train)))
 table(p/'T3_second_gate.csv',out)
 table(p/'T3_reached_second.csv',err)
 shutil.copyfile(D/'gdn_history.csv',p/'gdn_history.csv')
if __name__=='__main__':explain(D/'public')
