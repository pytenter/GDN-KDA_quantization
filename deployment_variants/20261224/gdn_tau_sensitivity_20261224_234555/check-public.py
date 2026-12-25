from pathlib import Path
import sys,os,json,csv,zipfile,re,collections,hashlib
root=Path(os.environ['RUN'])
def rd(p):return json.loads(p.read_bytes())
info=rd(root/'DONE.json')
assert info['verified'] is True and (info['ar'],info['speculative'],info['requests'])==(96,864,960)
rep={'ar':96,'sd':864,'verified':True,'stages':{}}
for phase,expected,qual in [('short',640,120),('speed',320,160)]:
 p=root/(root.name+'_'+phase)
 done=rd(p/'COMPLETED.json');assert done['requests']==expected
 audit=rd(p/'audit_raw.json');assert audit['physical']==expected and all(audit[x+'_ok'] for x in ['a1','identity','timing','policy','coverage','graph'])
 assert done['audit']==hashlib.sha256((p/'audit_raw.json').read_bytes()).hexdigest()
 c=collections.Counter()
 for model in ['9B','4B']:
  for card in [0,1]:
   for tag in ['qualAR','qualSD','runAR','runSD']:
    loc=p/'deploy'/model/'out'/(tag+str(card))
    a=rd(loc/'complete.json');assert a['passed']
    c[tag]+=a['requests']
    if tag.endswith('SD'):
     b=rd(loc/'tau9_bindings.json')
     assert b['count']==252 and len(b['rows'])==18 and all(x['graphs']==14 for x in b['rows'])
     assert set(x['tau'] for x in b['rows'])=={i/100 for i in range(20,61,5)}
     c['bindings']+=1
     if tag.startswith('qual'):
      q=rd(loc/'p12_checks.json')
      assert q['comparisons']==18630
      c['checks']+=q['comparisons']
 assert c['qualAR']+c['qualSD']==qual and c['runAR']+c['runSD']==expected and c['bindings']==8
 rep['stages'][phase]=dict(c)
with zipfile.ZipFile(root/'TAU_Sensitivity_Results.zip') as z:
 allow=('paired_times.csv plan.py tau9_spec.py score.py recheck.py recompute.py panel.csv jobs.csv data/source_panel.csv README.md CHECKSUMS.sha256').split()+['tables/'+n for n in 'REPORT.md decode.svg e2e.svg rates.csv effects.csv depth.csv aggregate.csv best_observed.csv anchor_check.csv CHECKSUMS.sha256'.split()]
 prefix='TAU_Sensitivity_Results/'
 assert sorted(z.namelist())==sorted(prefix+n for n in allow) and z.testzip() is None
 for f in allow:
  assert not re.search(rb'(/root/|/home/|/Users/|/data/|/mnt/|/private/tmp/|GPU-[A-Fa-f0-9]{8}-|BEGIN [A-Z ]*PRIVATE KEY|ssh-rsa|ssh-ed25519|gpuhome[.]|seetacloud[.]|ghp_[A-Za-z0-9]{20}|hf_[A-Za-z0-9]{20}|[0-9]{1,3}(?:[.][0-9]{1,3}){3}:\d{2,})',z.read(prefix+f)),f
 def rows(f):return list(csv.DictReader(z.read(prefix+f).decode().splitlines()))
 anchors=rows('tables/anchor_check.csv');assert len(anchors)==96
 rep['anchors']={k:sum(int(x[k]) for x in anchors) for k in ['input_ok','output_ok','policy_ok']}
 jobs=rows('jobs.csv');t=rows('paired_times.csv');assert len(t)==len(jobs)==960
 assert set(t[0])==set(jobs[0])|set('output_tokens decode_tokens ttft seconds decode_seconds rounds proposed accepted decisions one_more depth_hist sync_ns'.split())
 rep['files']=len(allow)
 z.extractall(sys.argv[1])
print(json.dumps(rep))
(Path(os.environ['WK'])/'post.json').write_text(json.dumps(rep,sort_keys=True))
