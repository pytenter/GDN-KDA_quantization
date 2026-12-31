"""Re-pair aligned AR and isolate changes in steady packet cadence. No token export."""
import csv,gzip,os,json,statistics,collections,sys,math
from pathlib import Path as P
ORR,PC,DL,new,out=map(P,sys.argv[1:]);ds=['MT','GSM','HE','8K','32K']
def read(f):return list(csv.DictReader(f.open()))
def write(n,x):
 with (out/(n+'.csv')).open('w',newline='')as ff:
  w=csv.DictWriter(ff,list(x[0]));w.writeheader();w.writerows(x)
def key(x):return tuple(x[k]for k in ['model','dataset','unit','turn'])
def pct(a,b):return 100*(a/b-1)
Q={};lookup={};pk=collections.defaultdict(list)
for b,folder,files in [('SH',ORR,['short_packets','speed_packets']),('PC',PC,['packets']),('DL',DL,[])]:
 for j in read(folder/'requests.csv'):
  if j.get('method',j.get('arm'))!='ar':continue
  if b=='DL'and 'main' not in j['role'].split('+') or b=='PC'and j['stage']not in ('short','long'):continue
  assert (b,key(j))not in Q and int(j['output_tokens'])==1+int(j['decode_tokens']) and float(j['decode_seconds'])>0
  Q[b,key(j)]=j;lookup[b,j['job_id']]=key(j)
 for fn in files:
  with gzip.open(folder/(fn+'.csv.gz'),'rt')as f:
   r=csv.reader(f);next(r);last={}
   for i,seq,tok,t in r:
    if (b,i)not in lookup:continue
    if i in last:pk[b,lookup[b,i]].append(round((float(t)-last[i])*1e6))
    else:assert abs(float(Q[b,lookup[b,i]]['ttft'])-float(t))<1e-5
    last[i]=float(t)
assert len(Q)==896*3
with new.open()as h:
 tele=json.loads(next(h));(out/'dl_telemetry.json').write_text(json.dumps(tele,indent=1))
 for row in map(json.loads,h):
  k=lookup['DL',row['job_id']];j=Q['DL',k]
  assert abs(float(j['decode_seconds'])-row['decode_seconds'])<1e-6 and int(j['decode_tokens'])==row['decode_tokens']
  j.update({x:row[x]for x in ('input_sha256','output_sha256','history_sha256')});pk['DL',k]=row['pack']
flags=[];packet=[];groups=[]
prior=json.load((out/'archive_check.json').open())
assert sum(x['exact']for x in prior['rows'])==896 and prior['ar_decode_graph']
for m in ('9B','4B'):
 ks=sorted(k for b,k in Q if k[0]==m and b=='PC')
 filt=collections.defaultdict(list)
 for i,k in enumerate(ks):
  sh,pc,dl=(Q[b,k]for b in ['SH','PC','DL'])
  assert all(sh[c]==pc[c]for c in ('input_tokens','output_tokens','stop'))
  assert sh['gpu']==dl['gpu']
  eq=[pc[x]==dl[x]for x in ('input_sha256','history_sha256','output_sha256','stop')]
  eq_len=all(pc[x]==dl[x]for x in ('input_tokens','output_tokens','stop'))
  exact=eq[0]and eq[2]and eq[3]
  v=dict(model=m,task=k[1],item=i,sh_shard=sh['gpu'],same_input=int(eq[0]),same_history_digest=int(eq[1]),same_output=int(eq[2]),same_stop=int(eq[3]),n_equal=int(eq_len),io_equal=int(exact))
  for b in ('SH','PC','DL'):
   j=Q[b,k];ps=pk[b,k];n=int(j['decode_tokens']);t=float(j['decode_seconds']);v[b+'_n']=n;v[b+'_ms']=1000*t;v[b+'_in']=j['input_tokens']
   assert len(ps)==n,(m,b,i,n,len(ps))
  flags.append(v);length=int(pc['output_tokens'])
  band='1-128' if length<=128 else '129-512' if length<=512 else '513-1024' if length<=1024 else '>1024'
  for label,yes in [('all',True),('same_IO',exact),('same_len',eq_len),('IO_changed',not exact),('same_input',eq[0])]:
   if not yes:continue
   for lev in ['all',band,k[1]]:filt[label,lev].append(k)
 for (sample,sub),items in filt.items():
  dct={}
  for b in ('SH','PC','DL'):
   rs=[Q[b,k]for k in items];s=lambda f:sum(float(r[f])for r in rs);n=s('decode_tokens');t=s('decode_seconds');x=t/n*1000
   dct[b]=x
   z=sorted(v for k in items for v in pk[b,k]);q=lambda p:z[round((len(z)-1)*p)]/1000
   packet.append(dict(model=m,batch=b,sample=sample,group=sub,requests=len(rs),decode_n=n,ms_tok=x,ttft_ms=s('ttft')*1000/len(rs),in_mean=s('input_tokens')/len(rs),out_mean=s('output_tokens')/len(rs),p10_ms=q(.10),p50_ms=q(.50),p90_ms=q(.90),p99_ms=q(.99),tail_us=(t*1e6-sum(z))/len(rs)))
  groups.append(dict(model=m,sample=sample,group=sub,n=len(items),SH_ms=dct['SH'],PC_ms=dct['PC'],DL_ms=dct['DL'],PC_SH_tps_pct=pct(dct['SH'],dct['PC']),DL_PC_tps_pct=pct(dct['PC'],dct['DL']),DL_SH_tps_pct=pct(dct['SH'],dct['DL'])))
write('ar_request_pairs',flags);write('ar_compare',groups);write('ar_packets',packet)
print('3 x',len(flags),'AR records; stream clocks checked')
