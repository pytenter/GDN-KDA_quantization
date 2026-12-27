from pathlib import Path
import math,csv,gzip,json,sys,collections
d=Path(sys.argv[1]);o=Path(sys.argv[2])
def readf(name):
 with gzip.open(d/name,'rt') as s:return list(csv.DictReader(s))
rs=readf('batches.csv.gz')
fr=json.loads((d/'freeze.json').read_bytes())
res=[];comparisons=[]
for b in fr['targets']:
 for v in ('S','R'):
  fixed=v+str(fr['scan'][str(b)][v]['best'])
  opts=[fixed,v+'tau']
  def take(a):return [x for x in rs if x['stage']=='test' and int(x['B'])==b and x['arm']==a]
  if any(len(take(a))!=math.ceil(256/b)*3 for a in opts): continue
  for a in opts:
   z=take(a)
   def q(k):return sum(int(x[k]) for x in z)
   def hist(k):return sum((collections.Counter({int(c):n for c,n in json.loads(x[k]).items()}) for x in z),collections.Counter())
   rounds=q('hardware_rounds');act=q('active_rounds');tokens=q('decode_n');ns=q('decode_ns')
   assert tokens==q('emissions')
   widths=sum(k*n for k,n in hist('schedule').items());assert widths==q('valid_rows')-q('issued')
   row=dict(model=fr['model'],batch=b,arm=a,tokens=tokens,card_s=ns/1e9,decode=tokens*1e9/ns,rounds=rounds,round_ms=ns/1e6/rounds,
    mean_k=q('proposed')/act,mean_L=q('accepted')/act,mean_N=tokens/act,active=act/rounds,tok_per_round=tokens/rounds,
    verify_rows=q('graph_rows'),valid_rows=q('valid_rows'),pad_rows=q('padding'),mixed_pct=100*q('mixed_k')/rounds,
    padding_pct=100*q('padding')/q('graph_rows'),phys_rows_per_token=q('graph_rows')/tokens,
    extra_draft=q('proposal_padding'),extra_draft_pct=100*q('proposal_padding')/(q('issued')+q('proposal_padding')),
    req_k=q('issued')/widths,proposal_exec_k=(q('issued')+q('proposal_padding'))/widths,physical_k=q('graph_rows')/widths-1,
    deep8_pct=sum(n for k,n in hist('depth').items() if k>=8)*100/act,readbacks_per_round=q('readbacks')/rounds,switch_us=q('switch_ns')/1e3/rounds)
   res.append(row)
  f,t=res[-2:]
  assert f['tokens']==t['tokens']
  bins={}
  for a in opts:
   bins[a]=collections.defaultdict(float)
   for x in take(a):bins[a][x['gpu'],x['group']]+=int(x['decode_ns'])
  assert sorted(bins[opts[0]])==sorted(bins[opts[1]])
  delta=lambda k:100*(t[k]/f[k]-1)
  period=f['card_s']*1e3/t['rounds']
  comparisons.append(dict(model=fr['model'],batch=b,backend=v,reference=fixed,units=len(bins[fixed]),wins=sum(bins[opts[1]][u]<v0 for u,v0 in bins[fixed].items()),
   pooled_pct=delta('decode'),N_pct=delta('mean_N'),active_pct=delta('active'),round_tokens_pct=delta('tok_per_round'),round_ms_pct=delta('round_ms'),
   rounds_pct=delta('rounds'),physical_verify_pct=delta('verify_rows'),logical_verify_pct=delta('valid_rows'),break_even_ms=period,
   ms_to_trim=t['round_ms']-period,cut_pct=100*(1-period/t['round_ms']),extra_s=t['card_s']-f['card_s'],
   round_reduction_s=(f['rounds']-t['rounds'])*f['round_ms']/1e3,round_cost_s=(t['round_ms']-f['round_ms'])*t['rounds']/1e3))
  h=comparisons[-1]
  assert abs(h['round_cost_s']-h['round_reduction_s']-h['extra_s'])<1e-5
for name,rows in [('mechanism',res),('paired_cost',comparisons)]:
 with (o/(fr['model']+'_'+name+'.csv')).open('w') as w:
  z=csv.DictWriter(w,fieldnames=rows[0]);z.writeheader()
  for r in rows:z.writerow({k:f'{x:.3f}' if type(x)==float else x for k,x in r.items()})

