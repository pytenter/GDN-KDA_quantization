"""Create a sibling run from verified parent sources, with no changes to the parent."""
import os,sys,hashlib,json,shutil,subprocess
from plan import ROOT,Path,variants,jobs,readrows,write,dump
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def link(dst,p):
 if not dst.exists():dst.symlink_to(p.resolve(strict=True))
 assert dst.samefile(p)
def edit(src,file,a,b):
 p=src/file;s=p.read_text()
 assert s.count(a)==1,(file,a)
 p.write_text(s.replace(a,b))
def patch(src):
 f='device43.py'
 edit(src,f,'import torch,os','import torch,os,qs_policy')
 edit(src,f,' graphs=set()',""" data=read(D/'control.json')
 assert sha(D/'control.json')==read(D/'protocol.json')['control']
 qs_policy.capture(on,decision,data)
 graphs=set()""")
 edit(src,f,'def bind(on,key,label):','def bind(on,key,label,tag):')
 edit(src,f,' if label not in STEPS:return',' if qs_policy.handles(on,label):return qs_policy.bind(on,key,label,tag)\n if label not in STEPS:return')
 edit(src,f,'def drive(on):','def drive(on):\n if qs_policy.handles(on,on.kind):return qs_policy.drive(on,readback)')
 f='controller.py'
 edit(src,f,' def prefill(self,key,label):',' def prefill(self,key,label,tag):')
 edit(src,f,"  if label in ('Q23',*device43.STEPS):","  if label in ('Q23',*device43.STEPS) or device43.qs_policy.handles(self,label):")
 edit(src,f,'device43.bind(self,key,label)','device43.bind(self,key,label,tag)')
 f='worker.py'
 edit(src,f,'   online.prefill(key,label)','   online.prefill(key,label,tag)')
 edit(src,f,'   l,=o.num_correct_drafts_per_req_cpu','   l,=o.num_correct_drafts_per_req_cpu\n   if "greedy" in o.p2:online.feedback.observe(o.p2["k"],int(l))')
 shutil.copyfile(ROOT/'qs_policy.py',src/'qs_policy.py')
 shutil.copyfile(ROOT/'serve_eval.py',src/'evaluate4.py')
 for p in src.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
 subprocess.run(['bash','-n',str(src/'single.sh')],check=True)
def driver(nx,out):
 v=(nx/'driver.py').read_text().replace("STAGES=['price','cal','panel','gateB','naturalA','naturalB']","STAGES=['naturalA','naturalB']")
 assert "STAGES=['naturalA','naturalB']" in v
 v=v[:v.index('def main():')]+"""def main():
 threading.Thread(target=watch,daemon=True).start()
 if not pair(['naturalA'],['naturalB']):raise RuntimeError('check ops/*.log in the failing stage')
 put('ops/gpu_done.json',status())
if __name__=='__main__':main()
"""
 compile(v,'driver.py','exec');(out/'driver.py').write_text(v)
def main(nx,base,phase):
 out=base.with_name(base.name+'_'+phase)
 assert base.parent==nx.parent and base.name.startswith('kda_r8_quick_') and phase in ('screen','confirm')
 os.umask(0o077)
 man=get(nx/'manifest.json');ready=get(nx/'bundle/ready.json')
 assert sha(nx/'bundle/models.json')==ready['sha'] and sha(nx/'frozen/models.json')==ready['base']
 for n in ['env4.sh','lib4.py','driver.py','device43.py','fit.py','reference.py','math4.py']:
  assert sha(nx/n)==get(ROOT/'source_pins.json')[n],n
 selected=os.environ.get('QS_METHODS','')
 default=list(variants())
 if selected:
  default=['Native3','Segmented3']+selected.split(',')
  assert len(default)==len(set(default)) and all(n in variants() for n in default)
 names=default if phase=='screen' else ['Native3']+get(base.with_name(base.name+'_screen')/'public/selection.json')['shortlist']
 assert phase!='confirm' or len(names)==3
 js=jobs(readrows(ROOT/'panel.csv'),phase,names)
 assert (selected or phase!='screen' or js==[{**r,**{x:int(r[x]) for x in ['rep','seq','cap']}} for r in readrows(ROOT/'jobs.csv')])
 for row in readrows(ROOT/'panel.csv'):
  p=get(Path(os.environ['FZ'])/'raw/AR'/(row['key']+'.json'))
  assert row['input_sha']==p['input_sha'] and p['n']>=2
 protocol=dict(phase=phase,scope='exposed development only',seed=446,parent=nx.name,parent_protocol=man['protocol'],model=ready['sha'],control=sha(base/'control.json'),source=sha(ROOT/'SHA256SUMS'),panel=sha(ROOT/'panel.csv'),methods=names,score='geometric mean of four paired card x length decode throughput ratios')
 if (out/'manifest.json').exists():
  assert get(out/'protocol.json')==protocol and get(out/'manifest.json')['protocol']==sha(out/'protocol.json')
  assert sha(out/'control.json')==protocol['control'] and get(out/'manifest.json')['jobs']==sha(out/'jobs.csv')
  assert get(out/'manifest.json')['runtime']=={x:sha(out/x) for x in ['env4.sh','lib4.py','driver.py','naturalA/sources.json','naturalB/sources.json']}
  return
 if out.exists():raise RuntimeError('Incomplete staging. Preserve this folder for diagnosis and use a new run id.')
 out.mkdir()
 for n in ['logs','pre','ops','code','public']:(out/n).mkdir()
 for n in ['env4.sh','lib4.py']:shutil.copyfile(nx/n,out/n)
 for n in ['draft','frozen','bundle','historical.csv','pre/mappings.json','pre/checks.log','pre/weights.rc']:link(out/n,nx/n)
 link(out/'control.json',base/'control.json')
 for role in ['naturalA','naturalB']:
  old=nx/role;work=out/role;src=work/'src'
  for n in ['ops','receipts','raw','src','private','results']:(work/n).mkdir(parents=True)
  for n in ('fixed','raw/AR','results/inputs.csv','results/assets.json','results/tensor_hashes.json','private/inputs.json','private/weights.rc','private/checks.log'):link(work/n,old/n)
  (work/'raw/R8_b08_lr2e-05').mkdir()
  cache=Path('/dev/shm')/out.name/role;cache.mkdir(exist_ok=True,parents=True);link(work/'cache',cache)
  assert sha(old/'sources.json')==ready['sources'][role]
  for name,h in get(old/'sources.json').items():
   assert Path(name).name==name and sha(old/'src'/name)==h
   shutil.copyfile(old/'src'/name,src/name)
  patch(src);dump(work/'sources.json',{f.name:sha(f) for f in src.iterdir() if f.is_file()})
 write(out/'jobs.csv',js);dump(out/'protocol.json',protocol)
 driver(nx,out)
 man.update(protocol=sha(out/'protocol.json'),jobs=sha(out/'jobs.csv'),runtime={x:sha(out/x) for x in ['env4.sh','lib4.py','driver.py','naturalA/sources.json','naturalB/sources.json']})
 dump(out/'manifest.json',man)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
