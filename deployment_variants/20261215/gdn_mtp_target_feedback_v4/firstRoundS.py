from onlineStatsS import *
import csv
m=dict(meta=read(Path('panel2/metadata.json')),devices=[r[1].strip() for r in list(csv.reader(open('ops/hardware.csv')))[1:]],ctl=read(Path('v3/fit/final-controller.json')),rows=[])
for idx in (0,1):
 for tag in ('screen','controls','baseR','new'):
  src=Path('v3/results' if tag in ('screen','controls') else 'results')/(tag+'-dev-r0-g'+str(idx))
  admit(src,m,tag)
p=m['rows'];assert len(p)==384
d=[]
for g in DATASETS:
 group={method:sorted([x for x in p if x['group']==g and x['method']==method],key=lambda x:x['key']) for method in set(x['method'] for x in p)}
 for k,v in sorted(group.items()):
  assert len(v)==16
  a=summarize(v); d.append(dict(group=g,method=k,**a))
  if k.startswith('v4'):
   for base in ('v3','dloop-full','svip-opt','v4history'):
    s=compare(v,group[base],446);print(g,k,base,*[round(s[t],2) for t in ('delta_pct','lo','hi','wins')])
df=pd.DataFrame(d)
df.to_csv('report/dev-first-verified.csv',index=False)
print(df.pivot(index='method',columns='group',values=['tok_s','N','k']).round(3).to_string())
