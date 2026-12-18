from initial import *
import re
d=Q/sys.argv[1]
s=d/'out/probe'
assert rd(s/'complete.json')==dict(suite='online',requests=8,passed=True)
assert int((d/'probe.rc').read_text())==0
cap=set((int(a),int(b)) for a,b in re.findall(r'REDUCTION_OFF_VERIFY (\d+) (\d+)',(d/'probe.log').read_text(errors='replace')))
keys=rd(d/'tasks.json')['probe']['keys']
manifest=rd(s/'manifest.json')
ans=[]
for key in keys:
 g=fold[key]['group'];rows=[]
 for m in ('lean11','svip-plus'):
  name=f'early:{g}:{key}:{m}:0.json'
  f=s/'requests'/name
  z=rd(f);u=rd(s/'rounds'/name)
  hist=fold[key]['device']^1
  a,p=rec(g,key,m,1)
  assert rd(H/f'out/{g}-hi-1-{hist}/manifest.json')['gpu_uuid']==manifest['gpu_uuid']
  b=z['ids'];assert z['input_sha256']==fold[key]['input_sha256'] and z['output_sha256']==digest(b)
  assert hashlib.sha256((s/'rounds'/name).read_bytes()).hexdigest()==z['rounds_sha256']
  assert b[-1] in (248044,248046) or len(b)==4096
  assert not {248044,248046}&set(b[:-1])
  assert len(b)<=4096 and sum(t['after']-t['before']for t in u)==len(b)-1
  ws=sorted(set(t['verify_width']for t in u))
  assert {(l,w) for l in range(32)for w in ws}<=cap,(key,m,ws,len(cap))
  assert all(t['graph'] and t['verify_width']==t['k']+1 and t['after']==min(t['before']+t['accepted']+1,len(b))for t in u)
  file2=Q/'rep2/out/probe/requests'/name
  if file2.is_file():
   short=rd(file2)['ids'];assert b[:len(short)]==short
  rows.append((a,b,z,ws))
 (a,b,z,ws),(a2,b2,y,ws2)=rows
 r=dict(key=key,original_first=first(a,a2),new_first=first(b,b2),new_equal=b==b2,
     old_c9_len=len(a),old_s1_len=len(a2),new_c9_len=len(b),new_s1_len=len(b2),
     old_c9_repeat=dup(a)*100,old_s1_repeat=dup(a2)*100,new_c9_repeat=dup(b)*100,new_s1_repeat=dup(b2)*100,
     new_c9_end=z['finish']['type'],new_s1_end=y['finish']['type'],new_c9_hash=digest(b),new_s1_hash=digest(b2),
     widths_c9=ws,widths_s1=ws2,input_hash=z['input_sha256'])
 print(list(r.values())[:14])
 ans.append(r)
save(sys.argv[1]+'_cases',ans)
print('observed (layer, width) captures',len(cap))
