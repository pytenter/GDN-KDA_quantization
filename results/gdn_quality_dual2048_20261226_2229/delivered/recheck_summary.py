"""Run from the de-identified release alongside summary.csv and independent.json."""
import csv, json, statistics, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
p=Path(__file__).parent
def table(file):
 with (p/file).open(newline='') as f:return list(csv.DictReader(f))
raw=table("scores.csv")
assert len(raw)==11864 and len({(x['model'],x['key'],x['arm']) for x in raw})==11864
proof=json.loads((p/'independent.json').read_text())
summ=table("summary.csv")
pairs=table("paired.csv")
assert len(summ)==16 and len(pairs)==4
for m in ('9B','4B'):
 for name,d,n in [('GSM8K','GSM',1319),('HumanEval','HE',164)]:
  G={(x['arm'],x['key']):x for x in raw if x['model']==m and x['dataset']==d}
  keys=sorted(k for a,k in G if a=='A1')
  assert len(keys)==n
  P=next(x for x in pairs if x['model']==m and x['task']==name)
  changes=[int(G['A1',k]['correct'])-int(G['A0',k]['correct']) for k in keys]
  assert int(P['A0_only'])==changes.count(-1) and int(P['A1_only'])==changes.count(1)
  assert f"{100*sum(changes)/n:.3f}"==P['delta_pp']
  prob=np.array([changes.count(1),changes.count(-1),changes.count(0)])/n
  b=np.random.Generator(np.random.PCG64(446+10*int(m=='4B')+int(d=='HE'))).multinomial(n,prob,size=50000)
  q=np.quantile((b[:,0]-b[:,1])*100/n,[0.025,0.975])
  assert [f"{i:.3f}" for i in q]==[P['low95_pp'],P['high95_pp']]
  for a in ('A0','A1','Fixed','TAU40'):
   S=next(x for x in summ if x['model']==m and x['task']==name and x['arm']==a)
   V=[G[a,k] for k in keys]
   z=sum(int(x['correct']) for x in V)
   cap=sum(x['stop']=='length' for x in V)
   assert int(S['n'])==proof[m]['per_method'][a+'_'+d]==n
   assert int(S['correct'])==z and S['score_pct']==f"{100*z/n:.3f}" and cap==int(S['clipped'])
   assert f"{100*(n-cap)/n:.3f}"==S['eos_pct'] and f"{100*cap/n:.3f}"==S['cap_pct']
   assert f"{sum(int(x['output_tokens']) for x in V)/n:.3f}"==S['mean_tokens']
   assert f"{sum(int(x['decode_tokens']) for x in V)/math.fsum(float(x['decode_seconds']) for x in V):.3f}"==S['decode_tok_s']
   eq=sum(all(x[k]==G['A1',x['key']][k] for k in ['input_sha256','output_sha256','stop','output_tokens']) for x in V)
   assert eq==int(S['equal_to_A1'])==(proof[m]['match_A1'][a+'_'+d] if a!='A1' else n)
   if a in ('Fixed','TAU40'):assert eq==n and all(x['correct']==G['A1',x['key']]['correct'] for x in V)
  print(m,name,'validated',4*n,'scores and paired interval')
done=json.loads((p/'QUALITY_DONE.json').read_text())
assert done["verified"] and done["timings"]==11864 and done["checked_spec"]==5932
assert hashlib.sha256((p/done["archive"]).read_bytes()).hexdigest()==done["sha256"]
print("PASS: release SHA-256, 11864 unique scores, 5932 audited speculative outputs, 16 aggregates and 4 paired contrasts.")
