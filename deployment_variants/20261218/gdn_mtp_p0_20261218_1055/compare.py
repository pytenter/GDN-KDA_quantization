"""Cross native history after processing equal inputs, and first real single-row AR. CPU only."""
import sys,json,torch,hashlib,itertools,os
from pathlib import Path
d=Path(sys.argv[1]);sys.path.insert(0,str(d/'src'))
from strict import describe,stats
torch.set_num_threads(2)
def read(f):return json.loads(f.read_bytes())
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def compare(u,v,n):
 a,x=load(u);b,y=load(v)
 if set(a)!=set(b):
  assert all(k.endswith('.gated') for k in set(a)^set(b))
  a={k:v for k,v in a.items() if k in b};b={k:v for k,v in b.items() if k in a}
 result=describe(a,b,n)
 logits=stats(x[:n],y[:n])
 choices=[]
 for z in [x,y]:
  w=z[:n]; s,ids=w.topk(2,dim=-1);arg=w.argmax(-1)
  choices.append(dict(arg=arg.tolist(),ties=(w==s[:,:1]).sum(1).tolist(),top2=ids.tolist(),scores=s.tolist()))
 return dict(left=u.name,right=v.name,common=n,logits=logits,choices=choices,**result)
root=d/'out';out=[]
for k in ['he-speed32-02','he-speed32-06']:
 for j in [1,2]:
  paths=sorted((root/'x/cross').glob('speed32-'+k+'-*-'+str(j)+'.w*.pt'))
  if not paths:continue
  ary=(root if len(sys.argv)<3 else Path(sys.argv[2])/'out')/'a'/(k+'.ar'+str(j)+'.pt')
  refs={}
  for p in paths:
   doc=read(p.with_suffix('').with_suffix('.json'))
   w=int(p.stem.split('.w')[-1]);r=next(r for r in doc['rows'] if r['label']=='width' and r['verify_width']==w)
   refs[p]=doc,r
   if ary.exists():
    aa=read(ary.parent/'manifest.json');xx=read(root/'x/manifest.json')
    assert all(aa[f]==xx[f] for f in ['gpu_uuid','model','controller','seed','sglang','ring'])
    assert aa['p0']['fix']==xx['p0']['fix']
    ar=read(next((ary.parent/'requests').glob('*:'+k+':ar:*')))
    orig=read(next((root/'x/requests').glob('*:'+k+':'+doc['source']+':*')))
    if ar['ids'][:j]!=orig['ids'][:j]:continue
    row=compare(ary,p,1)
    assert row['choices'][0]['arg']==[ar['ids'][j]]
    out.append(dict(key=k,position=doc['position'],generated=j,kind='ar',**row))
  for u,v in itertools.combinations(paths,2):
   a,x=refs[u];b,y=refs[v]
   if a['prefix']!=b['prefix'] or a['position']!=b['position']:continue
   n=next((i for i,(t,r)in enumerate(zip(x['cand'],y['cand']))if t!=r),min(len(x['cand']),len(y['cand'])))
   assert n>=1
   out.append(dict(key=k,position=a['position'],generated=j,kind='2x2',hist_equal=a['state']==b['state'],page_equal=a['prefix_pages']==b['prefix_pages'],**compare(u,v,n)))
(d/'comparisons.json').write_text(json.dumps(out,allow_nan=False))
print(d,len(out),[(x['kind'],x['generated'],x['first'],x['logits']['ne'])for x in out])
