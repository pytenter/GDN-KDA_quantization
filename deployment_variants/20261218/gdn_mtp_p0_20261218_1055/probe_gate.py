import sys,json,pathlib
d=pathlib.Path(sys.argv[1]);load=lambda p: json.load((d/p).open())
a=load('comparisons.json');w=load('widths.json')
assert sum(t['kind']=='ar' for t in a)==10 and len(a)==23
assert all(not t['first'] and t['logits']['ne']==0 for t in a)
assert len(w)>=88 and all(not t['first'] and t['logits_ne']==0 and t['taps']==257 for t in w)
assert {x['w2'] for x in w if x['kind']=='sweep'}==set(range(3,17))
assert sum(x['kind']=='early-merge'for x in w)>=2
for fname in (d/'out/x/requests').glob('*.json'):
 r=json.load(fname.open())
 ref=json.load(next((d/'out/a/requests').glob('*:'+r['key']+':ar:*.json')).open())
 assert ref['ids']==r['ids'] and ref['finish']==r['finish']
print('P0 probe passed',d,len(w),len(a))
