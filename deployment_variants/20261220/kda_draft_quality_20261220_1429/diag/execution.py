from runner import read,put,ids,dest
from pathlib import Path
def go(run,inputs,meta,order,args):
 ledger=[]
 for key in ['v3-speed8-096','v3-speed32-110','he-speed8-01','he-speed32-02']:
  ctx=read('private/context/'+key+'.json');anchors=ctx['starts'][:2]
  row=run(key,0,'causal',anchors[1]['anchor'])
  info=read(dest/(key+'.features.json'))
  assert row['n']==anchors[1]['anchor'] and row['input_len']==info['checkpoints']['prefill']
  assert info['checkpoints']['decode']==row['n']-1
  for z in anchors:assert ids(inputs[key]+row['ids'][:z['anchor']])==z['prefix_sha']
  ledger.append(dict(**info,hashes_ok=2,rows_per_step=1,decode_graph=row['trace']['graph']))
 put(dest/'check.json',ledger)
 print('PASS AR prefix hash check',sum(r['hashes_ok'] for r in ledger),[r['first'] for r in ledger])
