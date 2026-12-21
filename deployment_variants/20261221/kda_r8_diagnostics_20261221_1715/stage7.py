"""Construct a fresh diagnostic worker solely from the frozen parent runtime."""
from pathlib import Path
import os,json,shutil,hashlib
root=Path(os.environ['EX']);parent=Path(os.environ['NX'])
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def put(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,sort_keys=True)+'\n');tmp.replace(p)
def link(dest,p):
 if not dest.exists():dest.symlink_to(p.resolve(strict=True))
 assert dest.samefile(p)
assert root!=parent and root==Path.cwd()
s=root/'probe';src=s/'src';old=parent/'panel'
for n in ['lib4.py','env4.sh']:shutil.copyfile(parent/n,root/n)
for n in ['draft','frozen','bundle','historical.csv','pre/mappings.json','pre/checks.log','pre/weights.rc']:link(root/n,parent/n)
for n in ['ops','receipts','raw','src','private','results']:(s/n).mkdir(exist_ok=True,parents=True)
for n in ('fixed','raw/AR','results/inputs.csv','results/assets.json','results/tensor_hashes.json','private/inputs.json','private/weights.rc','private/checks.log'):link(s/n,old/n)
(s/'raw/R8_b08_lr2e-05').mkdir(exist_ok=True)
temp=Path('/dev/shm')/root.name/'probe'
temp.mkdir(parents=True,exist_ok=True);link(s/'cache',temp)
orig=get(old/'sources.json')
assert not list((s/'receipts').glob('*'))
for name,digest in orig.items():
 p=old/'src'/name;assert h(p)==digest
 shutil.copyfile(p,src/name)
shutil.copyfile('meter7.py',src/'meter7.py')
def edit(file,a,b):
 f=src/file;v=f.read_text()
 assert v.count(a)==1,a
 f.write_text(v.replace(a,b))
f='device43.py'
edit(f,'import torch,os','import torch,os,meter7')
edit(f,' graphs=set()',' meter7.capture(on)\n graphs=set()')
edit(f,'   return original(*args,**kw)',"""   meter7.mark(on,6)
   ret=original(*args,**kw)
   meter7.mark(on,7)
   return ret""")
edit(f,' if on.charges is not None:',""" if on.observer is not None:return meter7.live(on)
 if on.charges is not None:""")
f='cost4.py'
v=(src/f).read_text()
v=v[:v.index('  stage_id=os.environ')]+(root/'core7.part').read_text()+v[v.index(' finally:\n  on.keep'):]
(src/f).write_text(v)
edit(f,'import device43','import device43,meter7')
edit(f,'want=dict(plan[key])','want={min(plan[key]):plan[key][min(plan[key])]}')
edit(f,'flip=False,observe=None):','flip=False,observe=None,meter=None):')
edit(f,'  snap.restore()','  meter7.setup(on,meter)\n  snap.restore()')
edit(f,'  torch.cuda.synchronize();dt=now()-t','  if meter:meter7.finish(on,None)\n  torch.cuda.synchronize();dt=now()-t')
edit(f,'  return v\n def same','  if meter:v["probe7"]=meter7.read(on)\n  return v\n def same')
f='evaluate4.py'
v=(src/f).read_text()
v=v[:v.index('def check_cost')]+'''def check_cost(key,d,inputs,ref,mm,g,frozen,trained):
 ix=min(a for q,a in labels() if q==key)
 path=dest/f'{key}-{ix}.cost'
 z=read(path);assert z['restored']
 parent=Path(os.environ['NX'])
 u=read(parent/'panel/receipts'/(key+'.json'))
 orig=read(parent/'panel/ops'/u['op']/path.name)
 for field in ('prefix_sha','prefix','anchor','seed','kv','turn'):
  assert orig[field]==z[field],(key,field)
 for field,value in z['k3_ref'].items():assert orig['variants']['Native3'][field]==value,(key,field)
 assert len(z['ticks'])==len(z['profile'])==150
 return [path]
'''+v[v.index('def run_all'):]
(src/f).write_text(v)
for p in src.glob('*.py'):compile(p.read_text(),p.name,'exec')
put(s/'sources.json',{p.name:h(p) for p in src.iterdir() if p.is_file()})
m=get(parent/'manifest.json');m['package']=h(parent/'bundle/models.json')
put(root/'protocol.json',dict(scope='diagnostic only',parent=parent.name,source=h(s/'sources.json'),parent_protocol=m['protocol'],package=m['package'],base=orig['device43.py'],paired='31 first anchors, all 25 m,b, k=m+b and m+b+1, three repetitions per mode and order alternating; metered mode never used for wall deltas',cpu='8 equal marginal fees b=1,2. Refit all 4 folds. Primary clocks never include diagnostics.'))
import csv
jobs=[r for r in csv.DictReader((parent/'jobs.csv').open()) if r['stage']=='panel']
assert len(jobs)==31
with (root/'jobs.csv').open('w') as file:
 writer=csv.DictWriter(file,fieldnames=list(jobs[0]));writer.writeheader()
 for row in jobs:writer.writerow(dict(row,stage='probe'))
m.update(protocol=h(root/'protocol.json'),jobs=h(root/'jobs.csv'))
put(root/'manifest.json',m)
v=(parent/'driver.py').read_text().replace("STAGES=['price','cal','panel','gateB','naturalA','naturalB']","STAGES=['probe']").replace("('price','panel','gateB')","('price','panel','gateB','probe')")
v=v[:v.index('def main():')]+'''def main():
 threading.Thread(target=watch,daemon=True).start()
 assert stage('probe')
 put('ops/probe_complete.json',status())
if __name__=='__main__':main()
'''
(root/'diag_driver.py').write_text(v)
assert "STAGES=['probe']" in v and "'gateB','probe'" in v

