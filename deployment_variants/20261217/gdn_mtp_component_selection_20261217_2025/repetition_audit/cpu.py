from initial import *
import gzip,numpy as np
from collections import Counter,defaultdict
snap=Path(os.environ['SNAP'])
target='lean11';peer='svip-plus'
base=['ar','lean','lean11','svip-plus','svip-tuned','fixed3','svip-h16','svip-h24','specpp','dv']
def phash(a,n):
 seen=set();flags=[]
 for j in range(len(a)-n+1):
  y=tuple(a[j:j+n]);flags.append(y in seen);seen.add(y)
 return flags
def longest(a):
 if len(a)<2:return 0
 lo=0;hi=len(a)
 # Prefix windows support binary search for long repeats via 16-token candidates.
 tok=defaultdict(list)
 for i in range(len(a)-15):tok[tuple(a[i:i+16])].append(i)
 done={};long=0;dist=0
 for indices in tok.values():
  if len(indices)<2:continue
  for u,v in zip(indices,indices[1:]):
   if done.get(v-u,0)>u:continue
   j=16
   while v+j<len(a) and a[u+j]==a[v+j]:j+=1
   done[v-u]=u+j
   if j>long:long=j;dist=v-u
 return long,dist
allinfo=[];pairs=[];records=[]
for g in ('speed8','speed32'):
 ref={(x['key'],x['arm']):float(x['dup4']) for x in csv.DictReader(gzip.open(snap/'receipts'/f'{g}_natural.csv.gz','rt'))if x['device']=='0'}
 prompts=rd(H/'input-tokens.json')
 for key in sorted(k for k in fold if fold[k]['group']==g):
  seq={}
  inputs=prompts[key]['input_ids'];seen_in=set(grams(inputs))
  for m in base:
   if m.startswith('svip-h') and (m=='svip-h16')!=(g=='speed8'):continue
   a,r=rec(g,key,m);b,r2=rec(g,key,m,1)
   seq[m]=a,r
   assert len(a)<=4096 and not ({248044,248046}&set(a[:-1]))
   assert all(1<=q['k']<=15 and q['k']+1==q['verify_width'] and min(len(a)-q['before'],q['accepted']+1)==q['after']-q['before'] for q in r)
   cc=Counter(grams(a))
   d=sum(n-1 for n in cc.values())/(len(a)-3)
   assert abs(d-ref[key,'fast'if m.startswith('svip-h')else m])<1e-10
   l,dist=longest(a)
   allinfo.append(dict(group=g,key=key,arm=m,n=len(a),equal=a==b,eos=int(a[-1]in(248044,248046)),cap=int(len(a)==4096),dup4=d,dup16=statistics.mean(phash(a,16)),dup64=statistics.mean(phash(a,64))if len(a)>=64 else 0,top4=cc.most_common(1)[0][1],prior_run=l,offset=dist,dup4_also_input=sum(n-1 for gram,n in cc.items() if gram in seen_in)/(len(a)-3),rounds=len(r),swap_first=first(a,b)))
  for m in (peer,'ar','lean','fixed3'):
   a,x=seq[target];b,y=seq[m]
   i=first(a,b);c=min(len(a),len(b));w=next((q for q in x if q['before']<i<=q['after']),None)
   u=next((q for q in y if q['before']<i<=q['after']),None)
   # Earliest different k from same pre-round committed token count
   width=next((l['before'] for l,s in zip(x,y) if l['before']==s['before']and l['k']!=s['k']),None)
   pairs.append(dict(group=g,key=key,b=m,first=i,same_k_when_div=int(u['k']==w['k'])if u and w else None,first_width=width,common=c,identical=int(a==b),delta=dup(a)-dup(b),common_delta=dup(a[:c])-dup(b[:c]),first256_delta=dup(a[:min(256,c)])-dup(b[:min(256,c)]),first1024_delta=dup(a[:min(1024,c)])-dup(b[:min(1024,c)]),ab_cap=int(len(a)==4096)+2*int(len(b)==4096),end_a=len(a),end_b=len(b)))
   if m==peer and i and (width is None or width>=i):print('div w/out earlier width?',key,i,width)
 for m in base:
  s=[v for v in allinfo if v['group']==g and v['arm']==m]
  if not s:continue
  def avg(k):return statistics.mean(z[k] for z in s)
  r=dict(group=g,arm=m,keys=len(s),same=sum(z['equal'] for z in s),cap=sum(z['cap'] for z in s),avg_length=avg('n'),dup4=avg('dup4')*100,dup16=avg('dup16')*100,dup64=avg('dup64')*100,dup4_also_input=avg('dup4_also_input')*100,has256=sum(z['prior_run']>=256 for z in s),has1024=sum(z['prior_run']>=1024 for z in s))
  records.append(r);print(','.join(str(round(v,3) if type(v)==float else v)for v in r.values()))
 for m in [peer,'ar','lean','fixed3']:
  s=[z for z in pairs if z['group']==g and z['b']==m];s1=[z for z in s if z['first']]
  print(g,m,len(s1),'diff median',statistics.median(z['first']for z in s1),'same k',sum(z['same_k_when_div']or 0 for z in s1))
  for code in (None,0,1,2,3)if m==peer else [None]:
   p=[r for r in s if code is None or r['ab_cap']==code]
   if not p:continue
   print('cap',code,len(p),'pp raw,sameN,early256,early1024',*(round(100*statistics.mean(r[k]for r in p),3)for k in ('delta','common_delta','first256_delta','first1024_delta')),'contrib',round(100*sum(r['delta']for r in p)/32,3))
save('output.csv',allinfo);save('deltas.csv',pairs);save('overview.csv',records)
