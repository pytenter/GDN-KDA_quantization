"""Recompute eligibility from the persisted natural B03 and A1. No generated text."""
from tables import *
from extract import H
from snapshot import output_limit
from queuecheck import H as h
def export(base):
 meta=paneldata();plans=[];trials=[];labels=[];signals=[];rebuild=[];frozen=[]
 for key,d in meta.items():
  a=read(base/f'raw/r1-{key}-A1.json')
  b=read(base/f'raw/r1-{key}-B03.json')
  assert a['ids']==b['ids'] and a['finish']==b['finish']
  records=[p for p in (base/'ops').glob('*/'+key+'.validated.json') if read(p).get('signature')==b['signature']]
  if not records:continue
  assert len(records)==1
  proof=records[0];rootdir=proof.parent
  v=read(proof)
  assert all(sha(rootdir/r)==hash_ for r,hash_ in v['files'].items())
  copy=read(rootdir/(v['receipt']+'.json'))
  assert copy['ids']==b['ids'] and copy['finish']==b['finish']
  assert [(z['before'],z['L'],z['N']) for z in copy['trace']['rounds']]==[(z['before'],z['L'],z['N']) for z in b['trace']['rounds']]
  rebuild.append(dict(key=key,launch=rootdir.name,n=b['n'],sha=copy['output_sha'],finish=b['finish']['type'],rows=len(b['trace']['rounds']),receipt=sha(proof)))
  anchors=[]
  from split_plan import make_anchors
  mapping=make_anchors([r['before'] for r in b['trace']['rounds']])
  assert read(rootdir/(key+'.mapping.json'))==mapping
  where={i:[] for i in set(mapping.values())}
  for want,actual in mapping.items():
   kind='oct' if want.startswith('oct') else 'offset'
   reason='unavailable_after_'+b['finish']['type'] if actual is None else 'duplicate' if kind in where[actual] else 'shared' if actual in anchors else 'observed'
   plans.append(dict(key=key,kind=kind,requested=want,anchor=actual,remaining=None if actual is None else b['n']-actual,reason=reason))
   if reason=='observed':anchors.append(actual)
   where[actual].append(kind)
  for anchor in anchors:
   p=rootdir/f'{key}.{anchor}.snapshot.json';z=read(p)
   assert z['pass_restore'] and z['key']==key and z['anchor']==anchor and z['prefix']==b['input_len']+anchor-1
   y=a['ids'][anchor:];entries=z['branches'];walls=[x for x in entries if x['kind']=='wall'];obs=[x for x in entries if x['kind']=='check'][-15:]
   assert len(walls)==45==len(set((x['k'],x['repeat']) for x in walls)) and [x['k'] for x in obs]==list(range(1,16))
   assert all(x['wall_ns']>0 for x in walls)
   feat=next(x for x in entries if x['kind']=='features')
   assert feat['chain']==obs[-1]['chain'] and len(feat['features'])==15 and all(feat['argmax_equal'])
   for x in entries:
    shown,end=output_limit(x['raw'],4096-anchor,{156895})
    assert len(shown)==x['N'] and end==x['end'] and x['aligned']==(shown==y[:len(shown)])
    assert x['raw']==obs[x['k']-1]['raw']
   check=all(x['aligned'] for x in entries)
   clipped=any(x['clip'] for x in entries)
   strict=check and len(y)>16 and not clipped
   arow=dict(oct=int("oct" in where[anchor]),offset=int("offset" in where[anchor]),key=key,anchor=anchor,fold=d['fold'],cell=d['cell'],length=int(d['ling_tokens']),context=z['prefix'],remaining=len(y),signature=b['signature'],snapshot=z['snapshot'],prefix_sha=z['sha'])
   rec=dict(arow,strict=int(strict),aligned=int(check),clipped=int(clipped))
   frozen.append(dict(rec,receipt=sha(p),pages=z['pages'],seed=z['seed'],has_profile=int(any(x['kind']=='profile' for x in entries))))
   for x in entries:
    if x['kind'] not in ('profile','wall'):continue
    t=dict(rec,kind=x['kind'],k=x['k'],repeat=x['repeat'],N=x['N'],L=x['logical']-1,wall_ns=x['wall_ns'],switch_ns=x['switch_ns'],restore_ns=x['restore_ns'],end=x['end'],commit_sha=H(x['raw'][:x['N']]))
    if x['kind']=='profile':
     for phase,values in x['gpu'].items():
      for f,w in values.items():t[phase+'_'+f]=w
    trials.append(t)
   for x in obs:
    l=x['logical']-1
    labels.append(dict(rec,k=x['k'],N=x['N'],L=l,first_reject=l+1 if l<x['k'] and l<x['N'] else None,unclipped_N=x['logical'],observed=min(x['k'],x['N']),chain_same=int(x['chain']==feat['chain'][:x['k']]),right_censored=int(l==x['k'] or x['N']<=l),candidate_sha=H(x['chain']),delivered_sha=H(x['raw'][:x['N']])))
   for r,id_ in zip(feat['features'],feat['chain']):
    signals.append(dict(rec,argmax_checked=1,**r))
 write('anchor_plan.csv',plans);write('anchor_map.csv',frozen);write('rebuild.csv',rebuild)
 write('all_branches.csv',[t for t in trials if t['kind']=='wall'])
 write('strict_branches.csv',[t for t in trials if t['kind']=='wall' and t['strict']])
 write('profiles.csv',[t for t in trials if t['kind']=='profile'])
 write('labels.csv',labels);write('features.csv',signals)
 assert all(a['aligned'] for a in frozen)
 return len(trials)
if __name__=='__main__':print(export(Path(sys.argv[1])))
