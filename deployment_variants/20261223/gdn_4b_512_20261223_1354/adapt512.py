from pathlib import Path
import os
last=Path(os.environ['LAST'])
s=(last/'jobs4.py').read_text().replace("'plan/jobs_224.csv'", "'plan/jobs_512.csv','plan/controls_24.csv','selected.pt','binding512.json','DRIFT.md'").replace("'launch32.py'","'launch512.py'")
# Publish the launch hash only after all per-task dependencies have been bound.
s=s.replace("  assert rd(r/'complete.json')['requests']==len(jobs)","  assert rd(r/'complete.json')['requests']==len(jobs) and rd(r/'manifest.json')['protocol']==sha(proof)")
Path('jobs4.py').write_text(s)
s=(last/'ringcheck.py').read_text().replace("('presp'+str(d))","('qual'+str(d))").replace("p.with_name('prear'+str(d))","Path(__import__('os').environ['LAST'])/'out'/('prear'+str(d))").replace('assert len(rows)==760','assert len(rows)>760 and {r["width"] for r in rows}==set(range(2,17))')
Path('ring512.py').write_text(s)
for n in ('launch512.py','jobs4.py','ring512.py','bind512.py','validation.py'):compile(Path(n).read_text(),n,'exec')
print('ready')
