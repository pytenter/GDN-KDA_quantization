from plan_selection import *
import zipfile,subprocess,tempfile
v=sys.argv[1]
for f in ['PAPERS.md','README.md','analysis.py','report.py','verify_public.py']:shutil.copyfile(N/f,A/f)
with tempfile.TemporaryDirectory()as td:
 d=Path(td)/N.name;d.mkdir()
 for f in list(A.glob('*.csv'))+list(A.glob('*.md'))+list(A.glob('*.json'))+list(A.glob('*.png'))+[A/f for f in ['analysis.py','report.py','verify_public.py']]:
  if f.name not in ['verification.json','partial.json','plan_selection.py']:shutil.copyfile(f,d/f.name)
 for name in ['receipts','tables']:shutil.copytree(A/name,d/name)
 forbidden=[b'/Users/',b'/data01/',b'.gpuhome.',b'GPU-'+read(next((B/v/'out').glob('*/manifest.json')))['gpu_uuid'].split('-')[1].encode(),b'BEGIN PRIVATE KEY',b'github_pat_',b'ghp_',b'root@',b'password=']
 import gzip
 files=sorted(f for f in d.rglob('*')if f.is_file())
 for f in files:
  with (gzip.open(f,'rb')if f.name.endswith('.gz') else f.open('rb'))as stream:
   prev=b''
   while b:=stream.read(4*1024**2):
    assert not any(k in prev+b for k in forbidden),f
    prev=b[-64:]
 (d/'checksums.sha256').write_text(''.join(hashfile(f)+'  '+str(f.relative_to(d))+'\n'for f in files))
 output=subprocess.check_output([sys.executable,'-B',str(d/'verify_public.py'),str(d)],cwd=td)
 assert json.loads(output)['status']=='PASS'
 (A/'verification.json').write_bytes(output)
 shutil.copyfile(d/'checksums.sha256',A/'checksums.sha256')
 dest=B/(N.name+'_results.zip')
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED)as z:
  for f in files+[d/'checksums.sha256']:z.write(f,arcname=str(f.relative_to(d.parent)))
 print(output.decode(),hashfile(dest),dest.stat().st_size)
