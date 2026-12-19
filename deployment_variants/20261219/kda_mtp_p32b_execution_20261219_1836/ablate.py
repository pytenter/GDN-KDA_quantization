from statlib import *
def measures(d):
 m=index(d);by=group(rows(d/'replay_prefix.csv'),lambda x:x['method']);res=[]
 for family in ('F1','F2'):
  for v,ref in [('H','E'),('M','H'),('O','M'),('O','E')]:
   a,b=(by[name+family] for name in (v,ref));assert len(a)==len(b)==124
   pairs=[]
   for x,y in zip(a,b):
    assert all(x[p]==y[p] for p in ('prefix_sha','utility','k','N','L','preset_us'))
    pairs.append(dict(key=x['key'],dt=float(y['us'])-float(x['us']),k=int(x['k']),n=1,us=float(x['us']),old=float(y['us'])))
   for k in [0,2,3]:
    events=[r for r in pairs if not k or r['k']==k]
    a1,b1=vec(m,events,'dt','n','us','old')
    mask=b1[1]>0
    row=dict(family=family,baseline=ref+family,method=v+family,k=k or 'all',starts=len(events),saved_us=a1[0]/a1[1],gain=result(a1[3],a1[2]))
    add_ci(row,'saved_us',b1[0,mask]/b1[1,mask]);add_ci(row,'gain',result(b1[3,mask],b1[2,mask]));res.append(row)
 write(d/'T5_changes.csv',res)
 print(table([x for x in res if x['k']=='all'],dict(method='方法',baseline='对照',saved_us='省时',gain='增益',gain_low='下界',gain_high='上界')))
if __name__=='__main__':measures(Path(sys.argv[1]))
