"""Rebuild every result cell using only the anonymised bundle and a clean temporary cwd."""
from pathlib import Path
import sys,json,csv,gzip,hashlib,tempfile,subprocess,os,math,collections
if not __debug__:raise RuntimeError('Run with assertions enabled')
d=Path(sys.argv[1]).resolve()
def rows(path):
 with gzip.open(path,'rt')as f:yield from csv.DictReader(f)
def close(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10)
 except ValueError:return False
sums=(d/'checksums.sha256').read_text().splitlines()
for line in sums:
 code,path=line.split('  ',1)
 f=(d/path).resolve()
 assert d in f.parents and f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==code,path
def check(g):
 p=d/'receipts'
 n={(r['key'],r['arm'],r['rep']):r for r in rows(p/(g+'_natural.csv.gz'))}
 assert len(n)==1280
 tally=collections.defaultdict(collections.Counter)
 for v in rows(p/(g+'_rounds.csv.gz')):
  b=(v['key'],v['arm'],v['rep']);z=tally[b]
  assert int(v['i'])==z['rounds'] and int(v['before'])==1+z['N']
  assert 2<=int(v['width'])==int(v['k'])+1<=16
  assert 1<=int(v['N'])<=int(v['width']) and int(v['L'])<=int(v['k'])
  ck=len(v['obs'].split('|')) if v['obs'] else 0
  if b[1]=='specpp':assert int(v['k'])>=2 and v['obs'].split('|')[0]=='2'
  z.update(K=int(v['k']),N=int(v['N']),L=int(v['L']),rounds=1,checks=ck,reads=ck+int(v['feedback']))
 for b,r in n.items():
  assert int(r['N'])+int(r['first_packet'])==int(r['length'])<=4096
  if b[1]=='ar':continue
  for a in ['K','N','L','rounds','reads','checks']:assert tally[b][a]==int(r[a]),(b,a)
 cols=collections.defaultdict(dict)
 for x in rows(p/(g+'_prefix.csv.gz')):
  index=(x['key'],x['source'],x['plan'],x['arm'])
  assert int(x['width'])==int(x['k'])+1 and int(x['N'])<=int(x['raw_N'])<=int(x['width'])
  z=cols[index]
  assert x['rep'] not in z
  z[x['rep']]=tuple(x[k] for k in ['prefix','state','seed','snapshot','pages','generated','k','width','N','L','draft','output','actions','visited'])
 assert all(set(r)=={'0','1'}and r['0']==r['1'] for r in cols.values())
 starts=sum(r['reason']=='ok'for r in rows(p/(g+'_coverage.csv.gz')))
 assert len(cols)==starts*19
 return dict(requests=len(n),starts=starts,branches=len(cols)*2,rounds=sum(v['rounds']for v in tally.values()))
info={g:check(g)for g in ('speed32','speed8')}
with tempfile.TemporaryDirectory()as t:
 subprocess.run([sys.executable,'-I','-B',str(d/'analysis.py'),str(d),t],check=True,cwd=t,stdout=subprocess.PIPE)
 t=Path(t);out=d/'tables'
 assert sorted(f.name for f in t.iterdir())==sorted(f.name for f in out.iterdir())
 count=0
 for file in t.iterdir():
  s=out/file.name
  if file.suffix=='.csv':
   with file.open()as a,s.open()as b:
    for i,(x,y)in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
     assert all(close(u,v)for u,v in zip(x,y,strict=True)),(file.name,i)
     count+=len(x)
  else:assert json.loads(file.read_bytes())==json.loads(s.read_bytes())
 print(json.dumps(dict(status='PASS',coverage=info,files=len(list(t.iterdir())),cells=count,hashes=len(sums))))
