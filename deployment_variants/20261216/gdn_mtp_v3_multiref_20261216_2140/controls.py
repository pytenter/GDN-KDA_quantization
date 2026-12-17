from panel_stats import *
def ledger():
 logs=[json.loads(s) for s in (X/'events.jsonl').read_text().splitlines() if s]
 runs={};stats=[];checked={}
 for r in logs:
  if r['event']=='launch':runs[r['name']]=r['utc']
  if r['event']=='exit':stats.append(dict(name=r['name'],gpu=r['name'].split('-')[1],seconds=r['utc']-runs[r['name']],rc=r['rc']))
  if r['event']=='checked':checked[r['name']]=r['n']
 audit=[]
 for job,n in checked.items():
  d=X/'out'/job
  if not (d/'SEALED').exists():continue
  for row in (d/'SEALED').read_text().splitlines():
   h,k=row.split(None,1);assert sha((d/k).read_bytes())==h,k
  meta=read(d/'manifest.json');physical=read(d/'physical.json')
  assert meta['kmax']==15 and meta['ring']==32 and physical['ring_length']==32
  assert physical['buffers']['temporal']['dtype']=='torch.float32' and physical['state_kv_dtype']=='torch.bfloat16'
  assert meta['sglang']=='0.5.19' and meta['torch'].startswith('2.9.1') and meta['cuda']=='12.8' and meta['triton']=='3.5.1',str([meta[k] for k in ['sglang','torch','cuda','triton']])
  arg=meta['argv']
  for k,u in [('--context-length','40750'),('--max-total-tokens','40782'),('--chunked-prefill-size','4096')]:
   assert arg[arg.index(k)+1]==u
  info=dict(name=job,gpu=meta['gpu'],uuid=meta['gpu_uuid'],requests=n,peak=card(d),**{k:meta[k] for k in ('sglang','torch','cuda','triton','dispatch','code_sha256')})
  if meta['suite']!='ar':
   gr=read(d/'graphs.json');route=read(d/'target-path.json');c=read(d/'captures.json')
   assert gr['real_and_graph_batch']==1 and gr['target_split_count']==gr['draft_extend_split_count']==route['split_count']==32 and route['partial_dtype']=='torch.float32'
   assert gr['target_widths']==gr['draft_extend_widths']==list(range(2,17)) and c['extend']==list(range(2,17))
   assert read(d/'action-parity.json')['passed']
   info.update(checks=read(d/'action-parity.json')['checks'],graphs=c['count'],widths='2-16',splits=32)
  if meta['suite']=='qualify':
   assert read(d/'native-vs-segmented.json')['passed'] and read(d/'eager-graph.json')['pass_all']
   info.update(eager=read(d/'eager-graph.json')['comparisons'])
  audit.append(info)
 save('devices',audit);save('phase_wall',stats)
 store(Y/'environment.json',dict(git='661aa79a7c4fa2cb0111a2b64b2b7d6b6106e00a',revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',external_worktree=True,code=read(X/'sources.json'),sealed=audit,freeze=(X/'freeze.sha256').read_text().splitlines()))
def demo(phase='off'):
 old=read(X/'old.json');ps=inputs('old');items=natural(X/'out',phase,ps);out=[]
 for x in items:
  o=old[x['key']+':'+x['m']]
  out.append(dict(key=x['key'],group=x['group'],m=x['m'],device=x['device'],old=o['h'],new=x['h'],n=x['length'],match=x['h']==o['h'],end=x['finish']))
 save('vs_previous_'+phase,out)
if __name__=='__main__':ledger()
