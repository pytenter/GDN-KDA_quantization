"""Read only the post-run diagnostic traces. Link GPU events via CUDA correlation."""
from shared import *
import sys
def extract(root,out):
 bundle=[]
 for src in sorted(root.glob('kin-*.trace')):
  tag=read(src.with_suffix('.json'))
  k=tag['k'];arm=tag['arm']
  evs=read(src)['traceEvents']
  m=next(e for e in evs if e.get('name')=='KDA_MAIN' and e.get('cat')=='user_annotation')
  active=[e for e in evs if 'dur' in e and m['ts']<=e['ts']<m['ts']+m['dur']]
  gids=[e['args']['correlation'] for e in sorted(active,key=lambda x:x['ts']) if e.get('name')=='cudaGraphLaunch' and e.get('cat')=='cuda_runtime']
  labels=['mtp2']+(['predict'] if arm=='D' else [])+(['mtp3'] if k==3 else [])+['verify','extend']
  groups=dict(zip(gids,labels,strict=True))
  events=sorted((e['ts']-m['ts'],e['dur'],groups.get(e['args'].get('correlation'),'aux'),e['cat'],'dtoh' in e['name'].lower()) for e in active if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset'))
  assert set(groups.values()).issubset({x[2] for x in events})
  bundle.append(dict(sha=sha(src),turn=tag['turn'],arm=arm,k=k,events=events))
 assert len(bundle)==12
 save(out/'cuda_intervals.jsonl.gz',bundle)
def analyze(d):
 vals=[]
 for x in stream(d/'cuda_intervals.jsonl.gz'):
  e=x['events'];prev='mtp3' if x['k']==3 else 'predict' if x['arm']=='D' else 'mtp2'
  finish=max(t+dt for t,dt,g,_,_ in e if g==prev);start=min(t for t,dt,g,_,_ in e if g=='verify')
  elapsed=0.;stop=finish
  for t,dt,*_ in e:
   left=max(t,stop);right=min(t+dt,start)
   if right>left:elapsed+=right-left;stop=right
  assert start>=finish and start-finish>=elapsed-1e-6
  vals.append(dict(k=x['k'],arm=x['arm'],turn=x['turn'],gap_us=start-finish,busy_us=elapsed,idle_us=start-finish-elapsed,d2h_us=sum(dt for _,dt,_,_,c in e if c),graph_launches=len(set(z[2] for z in e)-{'aux'})))
 write(d/'cuda_gaps.csv',vals);print(*vals[:4],sep='\n')
if __name__=='__main__':
 if len(sys.argv)>2:extract(Path(sys.argv[1]),Path(sys.argv[2]))
 else:analyze(Path(sys.argv[1]))
