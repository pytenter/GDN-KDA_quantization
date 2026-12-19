import json,glob,sys,time,os
from collections import defaultdict
def read(p):return json.load(open(p))
phase=sys.argv[1];pairs=defaultdict(dict)
for p in sorted(glob.glob("raw/"+phase+"-*.sha")):
 d=read(p[:-4]+'.json')
 pairs[d['rep'],d['key']][d['method']]=d
methods=sorted(set(k for v in pairs.values() for k in v))
for group in ('8','32'):
 group_rows=[v for (_,k),v in pairs.items() if 'speed'+group in k and len(v)==len(methods)]
 if not group_rows:continue
 print(group,len(group_rows),'pairs',*[m+'=%.3f'%(sum(r[m]['decode_n'] for r in group_rows)*1e9/sum(r[m]['decode_ns'] for r in group_rows)) for m in methods])
