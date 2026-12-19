"""Package just this job and the six original public data dependencies."""
from shared import *
import sys,re,os,zipfile
here=Path(__file__).resolve().parent
root=here.parents[2]
result=root/'results'/here.name
p27=root/'results/kda_mtp_p26_p27_20261219_1012'
p31=root/'results/kda_mtp_p3_adaptive_pilot_20261219_1424'
def list_files(d):
 for f in sorted(d.rglob('*')):
  if not f.is_file() or f.name=='SHA256SUMS' or f.name.startswith('.') or '__pycache__' in f.parts:continue
  assert not f.is_symlink(),f.name
  yield f
def manifest(d):
 lines=[sha(f)+'  '+str(f.relative_to(d)) for f in list_files(d)]
 (d/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
def scan(p):
 b=gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes()
 assert not re.search(rb'(?:/Us' + rb'ers/|/ro' + rb'ot/|/da' + rb'ta01/|/ho' + rb'me/|GPU-[a-f0-9]{8}-|gh[pousr]_[0-9A-Za-z]{35,}|[a-z]+@(?:[0-9]{1,3}\.){3}[0-9]{1,3})',b),p.name
 if p.suffix in ('.gz','.json'):
  fields=[b'ids',b'input_ids',b'tokens_ids',b'output_ids',b'token_ids',b'hidden_states',b'prompt_text',b'messages',b'password',b'api_key',b'raw_text']
  assert not any(re.search(b'"'+key+rb'"\s*:',b) for key in fields),p.name
def pack(file):
 inputs=[p27/'strict_branches.csv',p27/'natural_rounds.jsonl.gz',p31/'training.json',p31/'requests.csv',p31/'inputs.csv',p31/'rounds.jsonl.gz']
 for folder in [here,result]:
  for s in (folder/'SHA256SUMS').read_text().splitlines():
   digest,f=s.split('  ',1);assert sha(folder/f)==digest
   inputs.append(folder/f)
  inputs.append(folder/'SHA256SUMS')
 def locate(f):
  if f.parent==p27 and os.getenv('P27'):return Path(os.environ['P27'])/f.name
  if f.parent==p31 and os.getenv('P31'):return Path(os.environ['P31'])/f.name
  return f
 for f in inputs:scan(locate(f))
 with zipfile.ZipFile(file,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in inputs:z.write(locate(f),str(f.relative_to(root)))
  z.writestr('START.md',f'# KDA P3.2a\n\n[中文研究报告](results/{here.name}/REPORT.md) · [九张表](results/{here.name}/TABLES.md) · [复算步骤](deployment_variants/20261219/{here.name}/README.md)\n\n包含复算所需的六份先前发布的小文件。运行需要 Python 3.12 与 NumPy 1.26.4。\n')
 with zipfile.ZipFile(file) as z:assert not z.testzip()
 print(len(inputs),file.stat().st_size,sha(file))
if __name__=='__main__':
 if sys.argv[1]=='manifest':
  for folder in [here,result]:manifest(folder)
 elif sys.argv[1]=='zip':pack(Path(sys.argv[2]))
 else:raise ValueError('manifest or zip')
