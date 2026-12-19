from tables import *
def run(d):
 allpairs=[]
 for p in sorted(d.glob('*.snapshot.json')):
  z=read(p)
  for t in z['branches']:
   if 'same_post' in t:
    allpairs.append(dict(key=z['key'],anchor=z['anchor'],w=t['k']+1,advance=t['logical'],**{k:int(v) for k,v in t['same_post'].items()},**t['seed_delta']))
 print(len(allpairs),{k:sum(int(x[k]) for x in allpairs) for k in t.get('same_post',allpairs[0]) if k in ['next_seed','state','target_kv','draft_kv','hidden_hash','next_top1','valid_ring','conv_hash']})
 print('max hidden abs/rel',max(x['max_abs'] for x in allpairs),max(x['rel_l2'] for x in allpairs))
 write('seed_check.csv',allpairs)
if __name__=='__main__':run(Path(sys.argv[1]))
