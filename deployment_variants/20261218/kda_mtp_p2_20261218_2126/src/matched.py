"""Auxiliary state backend pair, not included in the 1,152 natural requests."""
from tables import *
def main(base):
 pairs=[];runs=[]
 for mode in ('N3T','B'):
  copies=[p.parent for p in (base/'ops').glob('*/manifest.json') if read(p).get('mode')=='matched' and read(p)['block']==mode and (p.parent/'exit.rc').exists() and int((p.parent/'exit.rc').read_text())==0]
  assert len(copies)==1
  runs.append({p.name:read(p) for p in copies[0].glob('p2:*:paired*.json')})
 assert set(runs[0])==set(runs[1]) and len(runs[0])==10
 for name,a in sorted(runs[0].items()):
  b=runs[1][name]
  def schema(y):return [(x['L'],x['N'],x['w']) for x in y['trace']['rounds']]
  assert a['ids']==b['ids'] and a['finish']==b['finish'] and schema(a)==schema(b) and a['input_sha']==b['input_sha']
  pairs.append(dict(key=name.split(':')[1],rep=name.split(':')[-1][6],in_sha=a['input_sha'],out_sha=a['output_sha'],n=a['n'],first_a=a['first_n'],first_b=b['first_n'],end=a['finish']['type'],a_t=a['decode_ns'],b_t=b['decode_ns'],rounds=len(schema(a)),ratio=(b['decode_n']*a['decode_ns'])/(a['decode_n']*b['decode_ns'])))
 write('T2_backend.csv',pairs)
 t=[sum(r['n']-r['first_'+x] for r in pairs)*1.e9/sum(r[x+'_t'] for r in pairs) for x in ('a','b')]
 jsonfile('backend.json',dict(prompts=len(set(x['key'] for x in pairs)),pairs=len(pairs),dense=t[0],replay=t[1],ratio=t[1]/t[0],median=np.median([x['ratio'] for x in pairs]),scope='same-arithmetic 128-token warm diagnostic; separate engine blocks'))
if __name__=='__main__':main(Path(sys.argv[1]))
