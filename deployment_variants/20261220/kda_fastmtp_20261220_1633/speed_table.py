import statistics,csv,json
from pathlib import Path
from runner import h,read,put,ids,rows
from score import table
def go():
 by=[];receipts=[];arms=read('results/go_speed.json')['arms']
 a1={k['key']:k for k in rows('fixed/natural.csv') if k['repeat']=='1' and k['arm']=='A1'}
 for q in arms:
  for rep in [1,2,3]:
   folder=Path('raw/speed')/q/str(rep)
   sealed=read(folder/'complete.json');assert len(sealed)==160
   for name,digest in sealed.items():
    p=folder/(name+'.json')
    assert h(p.read_bytes())==digest
    r=read(p);k=r['k'];key=r['key'];a=a1[key]
    assert r['rep']==rep and r['arm']==q and r['input_sha']==a['input_sha'] and r['output_sha']==a['output_sha']==ids(r['ids'])
    assert r['n']==int(a['n']) and r['finish']['type']==a['end']
    tr=r['trace']['rounds']
    assert all(row['k']==k and row['ext_split']==16 and row['fold']==1 and row['w']==k+1 for row in tr)
    receipts.append(dict(arm=q,rep=rep,k=k,band=a['cell'].split('-')[0],key=key,output_sha=a['output_sha'],input_sha=a['input_sha'],length=r['n'],reason=a['end'],ttft_ns=r['ttft_ns'],total_ns=r['total_ns'],decode_ns=r['decode_ns'],decode_n=r['decode_n'],rounds=len(tr),accepted=sum(v['L'] for v in tr),sha=digest))
 for band in ['8K','32K']:
  for q in arms:
   for k in [1,2,3,4,5]:
    for rep in [1,2,3]:
     group=[r for r in receipts if (r['band'],r['arm'],r['k'],r['rep'])==(band,q,k,rep)]
     assert len(set(r['key'] for r in group))==len(group)==16
     def total(i):return sum(r[i] for r in group)
     by.append(dict(band=band,arm=q,k=k,rep=rep,tokens=total('length'),decode_tokens=total('decode_n'),decode_tps=total('decode_n')*1e9/total('decode_ns'),end_to_end_tps=total('length')*1e9/total('total_ns'),rounds=total('rounds'),N=(total('length')-16)/total('rounds')))
 summary=[]
 for band,q,k in sorted(set((r['band'],r['arm'],r['k']) for r in by)):
  v=[r for r in by if (r['band'],r['arm'],r['k'])==(band,q,k)]
  summ=dict(band=band,arm=q,k=k)
  for field in ['decode_tps','end_to_end_tps','N']:
   t=[r[field] for r in v]
   summ.update({field:statistics.median(t),field+'_min':min(t),field+'_max':max(t)})
  summary.append(summ)
 table('speed_requests.csv',receipts);table('speed_reps.csv',by);table('speed_summary.csv',summary)
if __name__=='__main__':go()
