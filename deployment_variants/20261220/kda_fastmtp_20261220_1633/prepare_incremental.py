"""Post-timing offline diagnostic only. No controller or paid resource launches here."""
from pathlib import Path
import shutil,os,sys,json,hashlib,csv
def patch(file,before,after):
 p=Path('src')/file
 s=p.read_text();assert s.count(before)==1,(file,before)
 p.write_text(s.replace(before,after))
root=Path.cwd()
tbl=list(csv.DictReader(open('results/speed_summary.csv')))
assert len(tbl)==20
assert all({int(r['k']) for r in tbl if r['band']==band and r['arm']==arm}==set(range(1,6)) for arm in ('A','R4') for band in ['8K','32K'])
p=root/'incremental'
p.mkdir()
shutil.copytree(root/'src',p/'src')
for name in ['stage.sh','runtime.sh','base.sh','extra.py']:shutil.copyfile(root/name,p/name)
for name in ('models','fixed','private','cache','Ling_KDA_FastMTP'):(p/name).symlink_to(root/name,target_is_directory=True)
os.chdir(p)
for subdir in ['ops','raw/R4','raw/A','results']:Path(subdir).mkdir(parents=True,exist_ok=True)
Path('raw/AR').symlink_to((root/'raw/AR').resolve(),target_is_directory=True)
for f in ('assets.json','tensor_hashes.json','inputs.csv'):(Path('results')/f).symlink_to(root/'results'/f)
sources=Path(os.environ['SOURCE_RUN'])
for f in ('controller.py','p1_kernel.py','actions.py'):
 shutil.copyfile(sources/'src'/f,Path('src')/f)
shutil.copyfile(sources/'results/models.json','results/models.json')
patch('worker.py'," if mode in ('fork','pilot'):\n  from telemetry"," if mode in ('quality','fork','pilot'):\n  from telemetry")
patch('worker.py',"  if mode in ('fork','pilot'):\n   control.update", "  if mode in ('quality','fork','pilot'):\n   control.update")
patch('worker.py',"  if mode=='quality':qa.committed(control,key,out)", """  if mode=='quality':
   qa.committed(control,key,out)
   control['start_score']=control['ext_by_w'][k+1].index_select(0,(out.accept_lens-1).long()).clone().reshape(-1)""")
patch('telemetry.py',"   if c['w']==4:c['extend_scores']=y","   c.setdefault('ext_by_w',{})[c['w']]=y")
patch('quality_probe.py','  chain,n,out=branch(15)\n  if smoke:',"""  chain,n,out=branch(15)
  from extra import collect
  collect(worker,b,args,kw,c,apply,launch,base,snap,r,chain,n,key,pos,smoke)
  if smoke:""")
print('Prepared isolated replay',flush=True)
