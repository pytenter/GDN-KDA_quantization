"""Independent checks on private probe data. No token ids, host or device ids exported."""
from tables import *
from select_route import select
def export(base,cross='cross01',fit='fit01'):
 op=base/'ops'
 stages={'locate':read(base/'frozen/protocol.json')['baseline'],'cross':cross,'fit':fit}
 if (op/'holdout.json').exists():stages['check']=read(op/'holdout.json')
 times=[];audit=[];evidence=[];manifest=[];plans=load('inputs.csv')
 panel=paneldata()
 for stage,tag in stages.items():
  d=op/tag
  if not d.exists() or not (d/'exit.rc').exists():continue
  assert int((d/'exit.rc').read_text())==0
  graph=read(d/'draft-route.json')
  for key,n in graph['hits'].items():
   shape=graph['captures'][key]
   evidence.append(dict(stage=stage,shape_key=key,count=n,**shape))
  data=[read(f) for f in sorted(d.glob('*.micro.json'))]
  if stage=='fit':
   selection=select(data);winner=read(base/'frozen/winner.json')
   assert selection['new']==winner['new'] and selection['decision']==winner['decision']
   for s,x in selection['ratio'].items():
    for t,val in x.items():assert math.isclose(val,winner['ratio'][str(s)][t],rel_tol=1e-12)
   jsonfile('winner.json',winner)
  for z in data:
   assert z['done']
   prompt=panel[z['key']]
   rec=dict(stage=stage,key=z['key'],cell=prompt['cell'],fold=prompt['fold'],anchor=z['anchor'],prefix=z['prefix'],turn=z['turn'],peak=z['peak'],snapshot=z['snapshot'])
   cases=z['rows'];runrefs={(a['k'],a['rep']):a for a in cases if not a['s'] and a['kind']=='check'}
   for r in cases:
    q=dict(rec,k=r['k'],s=r['s'],kind=r['kind'],rep=r['rep'],N=r['n'])
    if r['kind']=='check':
     ref=runrefs[r['k'],r['rep']]
     assert all(ref[n]==r[n] for n in ('score_sha','chain','emitted','state','target_kv','draft_kv','ties','target','n'))
     assert all(ref['mla'][n]==r['mla'][n] for n in ('query','kv','slots','physical','prefix'))
     audit.append(dict(q,**{n:r['mla'].get(n) for n in ('query','slots','kv','physical','max_abs','rel_l2','lse_abs','scale')},score_sha=r['score_sha'],state=r['state'],target_kv=r['target_kv'],draft_kv=r['draft_kv'],ties_max=max(r['ties']),identical_target=1,next_top1=int(ref['next_top1']==r['next_top1']),next_logits=int(ref['next_logits']==r['next_logits']),proposed_chain=int(ref['chain']==r['chain']),independent_rel=r['residual']['rel_l2']))
    elif r['rep']>0:
     v=dict(q,order=r.get('order'),wall_ns=r['wall_ns'])
     if r['kind']=='event':
      v.update({n+'_ms':t['ms'] for n,t in r['gpu'].items()})
      v.update({n+'_ms':t for n,t in r['inner'].items()})
     times.append(v)
  m=read(d/'manifest.json')
  manifest.append(dict(stage=stage,tag=tag,**{k:m[k] for k in ('gpu','torch','cuda','sglang','triton','python','numeric')},hits=sum(graph['hits'].values()),state=read(d/'state.json'),graph_shapes=len(graph['captures']),receipt=sha(d/'draft-route.json')))
 write('actual_graphs.csv',evidence);write('micro_checks.csv',audit);write('micro_raw.csv',times);jsonfile('execution.json',manifest)
if __name__=='__main__':export(Path(sys.argv[1]),*sys.argv[2:])
