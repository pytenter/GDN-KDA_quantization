from pathlib import Path
import json,hashlib,os,sys,shutil,copy
N=Path(__file__).resolve().parent
root=N.parents[2];B=root/'run'/N.name;A=root/'results'/N.name
old='gdn_mtp_v3_decision_audit_20261217_1031';W=B.parent/old;R=A.parent/old
def read(f):return json.loads(f.read_bytes())
def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
 b=(json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
 assert not f.exists() or f.read_bytes()==b,f
 f.write_bytes(b)
def seal(w):
 fs=sorted(x for x in w.rglob('*') if x.is_file() and x.name!='frozen.sha256')
 (w/'frozen.sha256').write_text(''.join(hashfile(f)+'  '+str(f.relative_to(w))+'\n'for f in fs))
 print(w,hashfile(w/'frozen.sha256'))
bands=['speed32','speed8']
internal=[base+ab for base in ('lean','linear')for ab in ('','10','01','11')]+['noadd','linno','risk','c4no','c4']
methods=internal+['svip-tuned','fast','dv','specpp','svip-plus','fixed3']
assert len(methods)==19
def fast(g):return 'svip-h16' if g=='speed8' else 'svip-h24'
def actual(g):return {m:(fast(g) if m=='fast' else m) for m in methods}
def chooser(m,best,first,later):
 assert 1<=m<=best<=15
 if m==15:return 15
 if best==m:return m+int(first if m==1 else later)
 return best if best==m+1 else -1
def config():
 c=read(W/'config.json')
 for g in bands:
  for m in internal[:8]:
   orig='lean' if m.startswith('lean') else 'linear'
   c['live'][g][m]=copy.deepcopy(c['live'][g][orig])
  c['methods'][g]=list(actual(g).values())
  for m in methods:c['kmin'][m]=1
 c['natural']=methods+['ar'];c['pilot_main']=methods
 return c
def task(g,dev,keys,phase,r=0):return dict(band=g,device=dev,rep=r,phase=phase,keys=keys,mode='test')
def make():
 def order(x):return hashlib.sha256(('446|'+x).encode()).hexdigest()
 folds=read(W/'folds.json');jobs={};tr={}
 for g in bands:
  choices=read(R/(g+'_chosen.json'));assert len(choices)==32 and all(e['fast']==fast(g) and e['dev']=='fixed3'for e in choices.values())
  train=[c['key'] for c in read(B/'training/new-test.json')['prompts'] if c['group']==g]
  tr['collect-'+g]=task(g,1,train,'collect')
  for d in range(2):
   for rep in (0,1):
    keys=sorted([k for k,x in folds.items() if x['group']==g and x['device']==d^rep],key=lambda k:order(str(rep)+'hi'+k))
    assert len(keys)==16
    for phase in (['highref','cost','hi','ar'] if rep==0 else ['ar','hi']):
     name=f'{g}-{phase}-{d}-{rep}'
     v=jobs[name]=task(g,d,keys,phase,rep)
     if phase=='hi':
      v['actual']={k:actual(g)for k in keys}
      v['order']={k:sorted(actual(g).values(),key=lambda m:order(str(rep)+k+m))for k in keys}
     if phase=='highref':
      for ph in ['qualify','smoke']:jobs[f'{g}-{ph}-{d}-0']=task(g,d,keys[:1],ph)
 save(B/'training/tasks.json',tr);save(B/'tasks.json',jobs)
 c=config()
 save(A/'methods.json',dict(base='8231a1e',bands={g:dict(names=actual(g),thresholds=c['bounds'][g],prices={m:hashlib.sha256(json.dumps(c['live'][g][m]['total']).encode()).hexdigest()for m in internal}) for g in bands},internal=internal,source=c['mr_refs'],r0_config=hashfile(W/'config.json'),ar='natural only',spec_grid=[0.1,0.3,0.5,0.7,0.9],dv_grid=[0.7,0.8,0.85,0.9],seed=446))
 for f in ['PROTOCOL.md','plan_selection.py']:shutil.copyfile(N/f,A/f)
 shutil.copyfile(W/'folds.json',A/'folds.json');shutil.copyfile(B/'tasks.json',A/'tasks.json')
 fs=[A/f for f in ('methods.json','PROTOCOL.md','plan_selection.py','folds.json','training.csv','tasks.json')]+[B/'training'/f for f in ('tasks.json','new-test.json','input-tokens.json')]+[W/'input-tokens.json']
 save(A/'plan.sha256.json',{str(x.relative_to(root)):hashfile(x)for x in fs})
if __name__=='__main__':make()
