from tables import *
def run(mirror):
 meta=paneldata()
 tasks=[]
 scores=[]
 observations=[]
 digests=[]
 references={}
 for d in sorted((mirror/'ops').glob('*/engine.log')):
  d=d.parent
  if not (d/'exit.rc').exists():continue
  code=int((d/'exit.rc').read_text())
  item=read(d/'manifest.json') if (d/'manifest.json').exists() else {}
  b=item.get('block');mode=item.get('mode')
  if mode in ('formal','fork'):continue
  bgroup=item.get('numeric','original')
  phase=dict(attempt=d.name,path=b,numeric=bgroup,mode=mode,exit_code=code)
  tasks.append(dict(phase,requests=len(list(d.glob('p2:*.json'))),snapshots=len(list(d.glob('*.snapshot.json'))),log_sha=sha(d/'engine.log')))
  if code!=0:continue
  for p in sorted(d.glob('p2:*.json')):
   x=read(p);_,key,k,tag=x['rid'].split(':')
   if b=='A0' or b=='A1':references[b,key,x['cap']]=x['ids']
   rows=x['trace']['rounds'];rr=rows if isinstance(rows,list) else []
   digests.append((dict(phase,key=key,k=k,tag=tag,cap=x['cap'],n=x['n'],end=x['finish']['type'],input_sha=x['input_sha'],output_sha=x['output_sha'],rounds=len(rr) if rr else rows,folds=sum(a['fold'] for a in rr),proposed=sum(a['k'] for a in rr),accepted=sum(a['L'] for a in rr),delivered=sum(a['N'] for a in rr),first_n=x['first_n'],peak=x['trace']['peak'],decode_ns=x['decode_ns'],total_ns=x['total_ns'],receipt_sha=sha(p)),x['ids']))
  for p in sorted(d.glob('*.snapshot.json')):
   z=read(p);common=dict(phase,key=z['key'],anchor=z['anchor'],turn=z['turn'],prefix=z['prefix'],snapshot=z['snapshot'],restore=z['pass_restore'])
   for x in z['branches']:
    if 'delta' in x:
     scores.append(dict(common,w=x['k']+1,**x['delta'],argmax_equal=x['argmax_match'],equal_post=x.get('same_post'),n=x['logical'],independent_rel=x['independent']['rel_l2'],first_layer=x.get('layers',{}).get('early'),layers=x.get('layers',{}).get('common'),ties=x['ties'],margin=x['margin'],actual_common_equal=x['raw']==z['branches'][1]['raw'][:x['logical']]))
   observations.append(dict(common,ar_history=z.get('history_aligned'),ar_rows=z.get('ar_n'),ar_argmax=z.get('ar_match'),ar_scores=z.get('ar_scores'),ar_early=z.get('ar_layers',{}).get('early'),forced_full=z.get('all',{}).get('logical'),reject_cases=[(x['rejection'],x['invariance']) for x in z['branches'] if 'rejection' in x],snapshot_sha=sha(p)))
 for r,y in digests:
  for ref in ('A0','A1'):
   try:a=references[ref,r['key'],r['cap']]
   except KeyError:continue
   r[ref+'_equal']=a==y;r[ref+'_first_diff']=delta(a,y)
 write('attempts.csv',tasks);write('T1_requests.csv',[r for r,_ in digests]);write('T1_common.csv',scores);write('T1_snapshots.csv',observations)
 summary=[]
 for tag,v in by(scores,lambda x:x['attempt']).items():
  summary.append(dict(attempt=tag,comparisons=len(v),scores_identical=sum(x['neq']==0 for x in v),argmax_vector_identical=sum(x['argmax_equal'] for x in v),delivery_identical=sum(x['actual_common_equal'] for x in v),max_abs=max(x['max_abs'] for x in v),independent_max_rel=max(x['independent_rel'] for x in v)))
 write('T1_summary.csv',summary);print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))
