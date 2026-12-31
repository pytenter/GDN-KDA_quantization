"""Check the independent archived AR panel using only redacted timings and pair flags."""
import csv,sys,json,math,statistics
from pathlib import Path
root=Path(sys.argv[1]);q=lambda p:list(csv.DictReader((root/(p+'.csv')).open()))
data=q('ar_request_pairs');assert len(data)==len({(v['model'],v['item'])for v in data})==896
assert sum(x['exact']for x in json.load((root/'archive_check.json').open())['rows'])==len(data)
lengths={'1-128':(1,128),'129-512':(129,512),'513-1024':(513,1024),'>1024':(1025,4096)}
cs=0
for r in q('ar_compare'):
 m=r['model'];lab=r['sample'];sub=r['group']
 same=lambda v:dict(all=True,same_len=v['n_equal']=='1',same_IO=v['io_equal']=='1',same_input=v['same_input']=='1',IO_changed=v['io_equal']=='0')[lab]
 def group(v):
  if sub=='all':return True
  if sub not in lengths:return v['task']==sub
  a,b=lengths[sub];return a<=int(v['PC_n'])+1<=b
 z=[v for v in data if v['model']==m and group(v)and same(v)];assert len(z)==int(r['n'])
 for b in ['SH','PC','DL']:
  x=sum(float(v[b+'_ms'])for v in z)/sum(int(v[b+'_n'])for v in z)
  assert abs(x-float(r[b+'_ms']))<1e-9
 for f,a,b in [('PC_SH_tps_pct','SH','PC'),('DL_PC_tps_pct','PC','DL'),('DL_SH_tps_pct','SH','DL')]:
  assert abs(100*(float(r[a+'_ms'])/float(r[b+'_ms'])-1)-float(r[f]))<1e-8
 cs+=1
print('AR subset rates checked',cs)
