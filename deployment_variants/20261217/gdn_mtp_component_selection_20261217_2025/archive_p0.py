from plan_selection import *
jobs=[]
for m in ['qualify','smoke']:
 import audit
 name='speed32-'+m+'-0-0';job=B/'in1/out'/name
 st=audit.audit(B/'in1',name)
 if m=='smoke':
  rows=[read(f) for f in (job/'cross').glob('*.json')]
  st.update(branches=sum(len(u['rows'])-3 for u in rows),forced_checks=sum(sum(bool(v.get('rollback_equal'))for v in u['rows'])for u in rows),legacy_header=True)
 else:
  for key in ['switches','action-parity','native-vs-segmented','numeric','eager-graph']:st[key]=read(job/(key+'.json'))
 jobs.append(st)
save(A/'internal_qualification.json',jobs)
deploy={l[66:]:l[:64] for l in (B/'local/deploy.sha256').read_text().splitlines()}
assert len(deploy)==22
save(A/'deployment.json',deploy)
