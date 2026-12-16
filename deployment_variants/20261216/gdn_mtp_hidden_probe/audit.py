from learn import *
def check(r,z):
 return all(r[n]==z[n] for n in ('k','graph_width','candidates','raw_output','accepted','state_after','graphs'))
def flags(raw):
 rows=raw['rows'];base=sorted([r for r in rows if not r['repeat']],key=lambda r:r['k'])
 c=base[-1]['candidates']
 assert len(base)==15
 return '+'.join(name for name,x in dict(unstable=any(not check(v,base[v['k']-1]) for v in rows),nonnested=any(v['candidates']!=c[:v['k']+1] for v in rows),mismatch=any(v['raw_output']!=v['reference_raw_output'] for v in rows),nonmonotone=any(x['accepted']>y['accepted'] for x,y in zip(base,base[1:])),eos=any(t in [248044,248046] for v in rows for t in v['raw_output'])).items() if x)
def fetch(src,p):
 name=p['key']+'.json';f=src/'prefixes'/name
 r=read(src/'receipts'/name)
 assert r['prefix_sha256']==sha(f) and r['teacher_sha256']==sha(src/'teacher-overrides'/name)
 data=read(f)
 assert len(data)==r['compared']==len(p['samples'])
 return data
def vec(f,r):
 v=np.load(f)
 assert v.shape==(31,4096) and v.dtype==np.uint16 and hashlib.sha256(v.tobytes()).hexdigest()==r['hp']['sha256']
 return v
def align(r,p,s):
 assert r['hash']==s['prefix_sha256'] and r['position']==s['position']
 c=next(a['candidates'] for a in r['rows'] if a['k']==15)
 a=r['hp'];off=p['prompt_tokens']+r['position']-2
 assert a['positions']==list(range(off,off+15)) and c[0]==s['anchor'] and a['inputs']==c[:-1] and a['top1']==c[1:]
def main():
 S=I/read(I/'tags.json')['capture']
 qa=I/'qa';qb=S/'qual'
 checks=read(I/'links/checks.json');assert checks['records']==sha(I/'links/records.json')
 old=read(I/'links/records.json');keys={x:i for i,x in enumerate(A['prefix']) if V3[i]}
 assert read(S/'complete.json')['passed'] and read(S/'gate.json')['total']==24
 qq=[];panel=[];ids=[];selected=[];records=[]
 for p in read(I/'qualification.json'):
  for a,b,s in zip(fetch(qa,p),fetch(qb,p),p['samples'],strict=True):
   h=a['hash'];raw=old[h]['raw'];align(b,p,s)
   vec(qb/'vectors'/(h+'.npy'),b)
   assert all(a[c]==b[c] for c in ['hash','wp','physical_ring','position','snapshot','metrics'])
   assert all(check(x,y) for x,y in zip(a['rows'],b['rows'],strict=True))
   assert a['metrics']==raw['metrics']
   qq.append(dict(key=p['key'],prefix=h,branches=len(a['rows']),max_error=b['hp']['max_error'],old_snapshot=int(raw['snapshot']==b['snapshot']),physical_ring=a['physical_ring'],identical=1,first_divergence='none'))
 write(O/'qualification.csv',qq)
 for p in read(I/'cases.json'):
  for r,s in zip(fetch(S,p),p['samples'],strict=True):
   align(r,p,s)
   h=r['hash'];d=old[h];z=d['raw'];i=keys.get(h,-1)
   x=vec(S/'vectors'/(h+'.npy'),r);match=z['snapshot']==r['snapshot']
   valid=all(r[v]==z[v] for v in ('position','hash','wp','natural_flush','physical_ring','metrics'))
   matchrows=all(check(w,next(a for a in z['rows'] if w['k']==a['k'] and w['repeat']==a['repeat'])) for w in r['rows'])
   reason=flags(z)
   if not match:
    assert len(r['rows'])==45
    reason2=flags(r)
   else:reason2=''
   assert (not reason)==(i>=0),(h,i,reason)
   if i>=0:
    assert A['input_hash'][i]==p['input_sha256'] and A['prompt_id'][i]==p['prompt_id']
    assert np.allclose(X[i],z['metrics'],atol=2e-6)
    for a in z['rows']:
     j=a['k']-1
     assert n[i,j]==len(a['raw_output']) and abs(A['clocks'][i,j,a['repeat']]-a['wall_ns']*1e-9)<1e-9
   ok=i>=0 and match and valid and matchrows
   meta=dict(group=p['group'],key=p['key'],prompt=p['prompt_id'],fold=p['fold'],prefix=h,id=i,position=r['position'],region=s['region'],input_hash=p['input_sha256'],wp=r['wp'],same_cache=int(match),same_metrics_ring=int(valid),same_output=int(matchrows),prior_reason=reason,recaptured_reason=reason2,new_branches=len(r['rows']),max_error=r['hp']['max_error'],vector_hash=r['hp']['sha256'],file='vectors/'+h+'.npy',file_hash=sha(S/'vectors'/(h+'.npy')),eligible_primary=int(ok))
   panel.append(meta)
   if ok:
    ids.append(i);records.append((d['prev'],d['token'],r['hp']['top1']))
   if not match:
    for a in r['rows']:selected.append(dict(prefix=h,k=a['k'],rep=a['repeat'],n=len(a['raw_output']),t_diag=a['wall_ns']*1e-9,same_cache=0,reason=reason2))
 assert len(set(ids))==len(ids)
 print(Counter((x['group'],x['same_cache'],x['prior_reason'],x['same_metrics_ring'],x['same_output']) for x in panel))
 write(O/'capture.csv',panel)
 if selected:write(O/'new_labels.csv.gz',selected)
 np.savez(U/'indices.npz',id=ids,**dict(zip(('prev','token','cid'),[np.array(a) for a in zip(*records)])))
if __name__=='__main__':main()
