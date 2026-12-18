from initial import *
from collections import Counter,defaultdict
parts=Counter();uniq=defaultdict(set);allrows=[];violations=[];totals=Counter()
for g in ['speed8','speed32']:
 c=Counter()
 for p in sorted((H/'out').glob(g+'-highref-*-0/cross/*.json')):
  t=rd(p);c['starts']+=1
  q={r['method']:r for r in t['rows'] if r['repeat']==0}
  assert len(q)==19
  for r in q.values():
   assert r['cand'][1:r['n']]==r['output'][:-1]
   assert r['n']==len(r['output']) and (r['n']==len(r['cand']) or r['cand'][r['n']]!=r['output'][-1])
  for a,b in itertools.combinations(q,2):
   r=q[a];s=q[b];ca=r['cand'];cb=s['cand'];oa=r['output'];ob=s['output']
   assert ca[0]==cb[0]
   if ca==cb:cat='same input'
   elif ca[:min(len(ca),len(cb))]==cb[:min(len(ca),len(cb))]:cat='nested input'
   else:cat='other'
   diff=first(oa,ob);bad=diff and diff<=min(len(oa),len(ob))
   c[cat]+=1
   if ca==cb:assert oa==ob and r["n"]==s["n"] and r["ring"]==s["ring"]
   m,n=sorted([len(ca),len(cb)])
   mark='same' if m==n else 'across' if m<4<=n else 'below' if n<4 else 'above'
   for pop in (['all','C9-11 vs S+1'] if {a,b}=={'lean11','svip-plus'} else ['all']):
    parts[g,mark,pop,'num']+=1
    parts[g,mark,pop,'diff']+=int(bool(bad))
    uniq[g,mark,pop,'num'].add(p.name)
    if bad:uniq[g,mark,pop,'diff'].add(p.name)
   if bad:
    c[cat+' diff']+=1
    violations.append(dict(group=g,key=t['key'],source=t['source'],start=t['generated'],type=cat,a=a,b=b,width_a=len(ca),width_b=len(cb),first_mismatch=diff,abs_index=t['generated']+diff))
   if {a,b}=={'lean11','svip-plus'}:
    c['vs_'+cat]+=1;c['vs_diff']+=int(bool(bad))
 print(g,dict(c));totals+=c
 allrows.extend(dict(group=g,metric=m,value=v) for m,v in c.items())
save('cross_audit.csv',allrows)
if violations:save('cross_mismatches.csv',violations)
print(totals)

rows=[]
for p in ['all','C9-11 vs S+1']:
 for s in ['same','across','above','below']:
  for g in ['speed8','speed32','both']:
   w=[g]if g!='both'else ['speed8','speed32']
   rows.append(dict(panel=p,band=g,mark=s,**{typ+a:sum(v(h,s,p,a)for h in w)for typ,v in [('pairs_',lambda *z:parts[z]),('starts_',lambda *z:len(uniq[z]))]for a in ['num','diff']}))
save('boundary.csv',rows)
