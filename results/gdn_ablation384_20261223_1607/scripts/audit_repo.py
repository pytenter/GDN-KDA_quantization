from check_raw import *
import sys
base=Path(sys.argv[1]).resolve()
source=base/'results/gdn_mtp_p1_20261218_1557/tools/inputs'
fp=json.load(open(base/'results/gdn_4b_512_20261223_1354/data/4B/fingerprint4.json'))
def manifest(p):
 return {s.split()[1]:s.split()[0] for s in p.read_text().splitlines() if s.strip()}
runtime=json.load(open(DATA/'runtime.json'))
checks={}
for m in ('9B','4B'):
 weights=manifest(DATA/(m+'.sha256'))
 if m=='9B':
  assert weights==manifest(source/'weights.sha256')
  files=manifest(source/'runtime.sha256')
 else:
  assert all(fp['files'][n]['sha256']==h for n,h in weights.items())
  files=fp['runtime']
 assert all(runtime[n]==h for n,h in files.items())
 checks[m]=dict(weights_checked=len(weights),runtime_checked=len(files),revision=fp['revision'] if m=='4B' else 'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
print('Weight and runtime fingerprints matched',checks)
(TABLES/'fingerprints.json').write_text(json.dumps(checks,indent=2))
