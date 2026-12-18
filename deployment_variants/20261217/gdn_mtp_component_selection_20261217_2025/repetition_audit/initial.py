from pathlib import Path
import csv,sys,os,json,hashlib,array,collections,statistics,itertools,math
H=Path(os.environ['H']);Q=Path(os.environ['Q'])
def rd(p):return json.loads(p.read_bytes())
def save(name,rows):
 with (Q/(name if name.endswith('.csv') else name+'.csv')).open('w')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def digest(ids):return hashlib.sha256(array.array('I',ids)).hexdigest()
def first(a,b):
 return next((i for i,(x,y)in enumerate(zip(a,b),1)if x!=y),0 if len(a)==len(b)else min(len(a),len(b))+1)
def grams(a):return [tuple(a[i:i+4])for i in range(len(a)-3)]
def dup(a):
 m=grams(a)
 return 1-len(set(m))/max(1,len(m)) if m else 0
def rec(g,k,m,d=0):
 i=fold[k]['device']^d;stage='hi' if m!='ar' else 'ar'
 q=H/f'out/{g}-{stage}-{d}-{i}';name=f'early:{g}:{k}:{m}:{i}.json'
 r=rd(q/'requests'/name)
 assert digest(r['ids'])==r['output_sha256'] and r['input_sha256']==fold[k]['input_sha256']
 return r['ids'],rd(q/'rounds'/name) if m!='ar' else []
fold=rd(H/'folds.json')
if __name__=='__main__':
 for g in ('speed8','speed32'):
  print(g)
  for key in sorted(k for k,x in fold.items()if x['group']==g):
   a,ar=rec(g,key,'lean11');b,br=rec(g,key,'svip-plus');z,_=rec(g,key,'ar');i=first(a,b);u=first(a,z);v=first(b,z)
   def mark(r):
    w=next((x for x in r if x['before']<i<=x['after']),None)
    return (w['before'],w['k'],i-w['before']) if w else None
   if abs(dup(a)-dup(b))>.25 or i and i<30:
    print(key,*[str(len(t))+'/'+str(round(dup(t)*100))for t in (a,b,z)],'i',i,u,v,mark(ar),mark(br))
