from staging import band
def reqname(key,arm):return f'early:{band(key)}:{key}:{arm}:0.json'
def validate(y,key,arm,model,x,pos,qual,c):
 d=y['k'];a=y['actions'];ms=y['decisions'];l=y['accepted'];n=y['after']-y['before']
 assert y['graph'] and y['verify_width']==d+1 and 1<=d<=15 and y['before']==pos and y['method']==arm
 assert y['group']==band(key) and 1<=n<=l+1<=d+1 and (n==l+1 or y['after']==x['output_tokens'])
 assert sum(y['bursts'])==y['draft_graph_steps']==d-1 and y['sync_ns']>=0 and y['wall_ns']>0
 if arm in ('owo','ucbspec','ucb4'):
  from tracecheck import Replay
  if pos==1:c['policy']=Replay(arm)
  assert 'observed' in y and y['policy_ns']>=0
  assert a==[d] and ms==[0] and y['bursts']==[d-1]
  c['policy'].check(d,l,y['observed'])
 elif arm.startswith('fixed'):
  assert d==int(arm[5:]) and not ms and not a and y['bursts']==[d-1]
 else:
  assert ms and len(a)==len(ms) and a[-1]==d and all(v<0 and ms[j]-v==ms[j+1] for j,v in enumerate(a[:-1]))
  if arm!='v3':
   assert ms==list(range(2 if arm=='specpp' else 1,ms[-1]+1))
   if arm=='linearTau11':assert d==ms[-1]+1 and type(y['p12_extend'])==bool
   else:assert d==ms[-1] or d==15 and ms[-1]==14
  else:assert ms[0]==1 and all(v in [-1,-2] for v in a[:-1]) and d>=ms[-1]
 if arm=='dv':
  if pos==1:c['gamma']=.6;c['smooth']=None
  assert y['gamma']==c['gamma'] and y['smooth']==c['smooth']
  sm=l/d if c['smooth'] is None else .5*c['smooth']+.5*l/d
  c['smooth']=sm;c['gamma']=.9*y['gamma']+.1*(y['gamma']+(.01 if sm<=.9 else -.01))
 if qual:
  if pos==1:c['ring']=[0,0,0]
  r,b,f=c['ring'];f=int(f or r>16);assert y['ring_before']==[r,b,f]
  z=x['input_tokens']+pos-1
  assert y['verify_positions']==list(range(z,z+d+1)) and y['candidates'][0]==x['ids'][pos-1]
  prefix=next((j for j,(s,t) in enumerate(zip(y['candidates'][1:],y['argmax'])) if s!=t),d)
  assert prefix==l and y['raw_emitted']==y['argmax'][:l+1] and y['raw_emitted'][:n]==x['ids'][pos:pos+n]
  r2=l+1 if f else r+l+1;b2=(b+r)%32 if f else b
  c['ring']=[r2,b2,int(r2+2*(d+1)>32)]
  assert y['ring_after']==c['ring'] and (r2+b2)%32==(pos+l)%32
  if arm=='linearTau11':
   assert len(y['switch_checks'])==len(ms) and all(t['action']==a[j] for j,t in enumerate(y['switch_checks']))
  if arm=='specpp':
   pr=1.
   assert len(y['spec_audit'])==len(ms)
   for j,(step,prior,current,prob,p,stop) in enumerate(y['spec_audit']):
    pr*=prob
    assert abs(pr-p)<1e-5 and step==ms[j] and bool(stop)==(1-p>(.5 if model=='9B' else .9))
    assert (a[j]==step if stop else a[j]==(15 if step==14 else -1))
  if arm=='dv':
   assert len(y['dv_audit'])==len(ms)
   for j,v in enumerate(y['dv_audit']):assert a[j]==(ms[j] if v<y['gamma'] else 15 if ms[j]==14 else -1)
 return y['after']

