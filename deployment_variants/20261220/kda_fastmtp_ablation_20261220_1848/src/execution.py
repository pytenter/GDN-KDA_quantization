"""All comparisons to future y are post-seal and run on the collector."""
import os,sys,json,hashlib
from pathlib import Path
from runner import rows,read,put,ids,h,dest
def job(q,key):
 return Path('raw')/q/(key+'.json')
def check(doc,key,x,q,panel,ref):
 assert ids(x)==doc['input_sha']==ref['input_sha']
 assert ids(doc['ids'])==doc['output_sha']==ref['output_sha'],(key,doc['output_sha'],ref['output_sha'])
 assert len(doc['ids'])==doc['n']==int(ref['n']) and doc['finish']['type']==ref['end']
 for r in panel:
  a=int(r['anchor'])
  assert ids(x+doc['ids'][:a])==r['prefix_sha'] and len(x)+a-1==int(r['context']) and doc['n']>a+16
 if q!='AR':
  from qa_collect import validate
  validate(doc,key,x,q,panel,ref)
def go(run,inputs,meta,order,args):
 if os.environ['P2_MODE'] in ('fixed-speed','timing-probe'):
  import fixed_speed
  return fixed_speed.go(run,inputs,meta,order,args)
 q=os.environ['QHEAD']
 panel=rows('fixed/panel.csv')
 historical=[r for r in rows('fixed/natural.csv') if r['repeat']=='1']
 ref={r['key']:r for r in historical if r['arm']==('B03' if q=='A' else 'A1')}
 assert len(ref)==32
 if q!='AR': assert read('raw/AR/complete.json')['n']==32
 keys=sorted(inputs,key=lambda s:(len(inputs[s]),s))
 if q not in ('A','AR'):keys=[k for k in keys if any(r['key']==k for r in panel)]
 test=[min((r['key'] for r in panel if r['cell'].startswith(g)),key=lambda k:(int(ref[k]['n']),k)) for g in ('8K','32K')]
 seq=list(dict.fromkeys(test+keys))
 put(dest/'plan.json',dict(head=q,order=seq,checks=test))
 done={}
 for key in seq:
  path=job(q,key);p=path.with_suffix('.sha')
  f=[r for r in panel if r['key']==key]
  if p.exists():
   assert read(p)==h(path.read_bytes());doc=read(path)
  else:
   doc=run(key,0 if q=='AR' else 3,'main',4096)
   doc.update(attempt=dest.name,q=q)
  check(doc,key,inputs[key],q,f,ref[key])
  if not p.exists():
   put(path,doc);put(p,h(path.read_bytes()))
  done[key]=read(p)
  print('SEALED',q,key,len(f),len(done),flush=True)
  if 'smoke' in args and len(done)==2:return
 put(Path('raw')/q/'complete.json',dict(n=len(done),files=done))
