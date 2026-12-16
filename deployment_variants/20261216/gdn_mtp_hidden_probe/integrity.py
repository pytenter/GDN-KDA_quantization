from facts import *
import re
a=lines(O/'capture.csv')
assert len(a)==len(set(x['prefix'] for x in a))==1024
assert len(set(x['prompt'] for x in a))==32
assert all(x['same_output']=='1' and x['same_metrics_ring']=='1' for x in a if x['eligible_primary']=='1')
assert len(lines(O/'qualification.csv'))==24
assert len(lines(O/'guard.csv'))==24
assert len(lines(O/'hypotheses.csv'))==len(lines(O/'speed_tests.csv'))==12
assert len(lines(O/'cost_rounds.csv'))==960 and len(lines(O/'cost_alignment.csv'))==64
assert len(lines(O/'folds.csv'))==384
assert all(r['cache_same']=='1' and float(r['error'])<1e-6 for r in lines(O/'cost_alignment.csv'))
assert all(int(q['identical'])==1 and int(q['branches'])==15 for q in lines(O/'qualification.csv'))
assert all(int(q['gate_changes'])==int(q['action_changes'])==0 for q in lines(O/'guard.csv'))
for f,v in read(I/'freeze.json').items():assert (protocol_sha() if f=='protocol.json' else sha(I/f))==v, f
assert sum(int(r['eligible_primary']) for r in a)==927
for path in re.findall(r'\]\(([^)]+)\)',(O/'REPORT.md').read_text()):assert (O/path).is_file(),path
assert len(lines(O/'captions.csv'))==10
for j in range(1,11):
 for ext in ('png','pdf'):assert (O/'figures'/f'fig{j:02}.{ext}').stat().st_size>5000
assert (O/'REPORT.html').read_text().count('data:image/png;base64')==10
for g in glist:
 for rep in range(3):
  a=load(U/f'predictions-{g}-{rep}.npz');assert (a['m']<15).all() and (G[a['i']]==g).all()
  assert np.unique(K[a['i']]).size==16
 for z in get('table5',g,scope='both'):
  assert abs(float(z['tps'])-float(z['tokens'])/float(z['seconds']))<1e-8
 for r in get('table6',g,scope='both'):
  assert abs(float(r['real'])-float(delay(g,r['policy'])['tps']))<1e-7
for tag in ['qa',read(I/'tags.json')['capture'],read(I/'tags.json')['cost']]:
 assert (I/'logs'/(tag+'.exit')).read_text().strip()=='0'
for f in ['REPORT.md','REPORT.html']:
 text=(O/f).read_text()
 assert not re.search(r'(?i)\b(nan|inf|undefined)\b',text)
dump(O/'integrity.json',dict(capture=1024,qualified=24,prompts=32,scope='historical clocks and real hidden vectors, independent shadow calls',cost_rounds=960,panels=[sizeinfo(g) for g in glist],figures=10,gate=read(O/'gate.json'),status='pass'))
print('Integrity checks passed')
