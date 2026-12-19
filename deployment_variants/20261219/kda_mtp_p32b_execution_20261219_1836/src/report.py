"""CPU recomputation from sanitized requests and round traces only. Python + numpy."""
from pathlib import Path
from collections import defaultdict,Counter
import os,sys,hashlib,csv,json,gzip,statistics as st
import numpy as np
def read(p):return list(csv.DictReader(open(p)))
def js(p):return json.loads(Path(p).read_text())
def num(v):return f'{v:.3f}' if isinstance(v,(float,np.floating)) else v
def save(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader()
  for r in rows:w.writerow({k:num(v) for k,v in r.items()})
def stream(p):
 with gzip.open(p,'rt') as f:
  for r in f:yield json.loads(r)
def times(a):
 tok=sum(int(x['decode_n']) for x in a);ns=sum(int(x['decode_ns']) for x in a)
 n=sum(int(x['n']) for x in a);allns=sum(int(x['total_ns']) for x in a)
 return np.array([tok,ns,n,allns],float)
def speed(t):return t[...,::2]*1e9/t[...,1::2]
def pair(band,m,b,by):
 keys=sorted(set((r['entropy'],r['key']) for r in by[m]))
 def totals(method):
  return np.array([times([r for r in by[method] if r['key']==k]) for e,k in keys])
 a=totals(m);z=totals(b)
 assert len(keys)==16 and keys[7][0]!=keys[8][0]
 rng=np.random.default_rng(19031)
 ix=np.hstack([rng.integers(0,8,(10000,8)),rng.integers(8,16,(10000,8))])
 boot=(speed(a[ix].sum(1))/speed(z[ix].sum(1))-1)*100
 v=speed(a.sum(0));u=speed(z.sum(0));r=speed(a)/speed(z)
 for i,metric in enumerate(['decode','e2e']):
  lo,hi=np.percentile(boot[:,i],[2.5,97.5])
  yield dict(band=band,pair=m+'/'+b,metric=metric,keys=len(keys),candidate=v[i],base=u[i],delta_tok_s=v[i]-u[i],lift_pct=(v[i]/u[i]-1)*100,lo_pct=lo,hi_pct=hi,wins=int(sum(r[:,i]>1)),median_pct=float((np.median(r[:,i])-1)*100))
def controller(d,by,dec):
 rows=[];flat=[]
 runs=list(stream(d/'diagnostics.jsonl.gz'))
 assert len({x['key'] for x in runs})==32
 assert len({(x['key'],x['turn']) for x in runs})==len(runs)
 for band in by:
  names={x['key'] for x in by[band]['A']}
  for m in 'CDEF':
   part=[];sw=[];v=defaultdict(list);out=Counter();checks=0;cnt=0
   for x in runs:
    if x['key'] not in names:continue
    assert x['ok']
    profiles=[b for b in x['branches'] if b['code']==m and 'parts' in b]
    assert len(profiles)==1
    prof=profiles[0];sw.append(prof['switch_ns']/1000);part+=prof['parts'];cnt+=1
    for typ in ('live','preset','native','fixed2'):
     e=[q for q in x['branches'] if q.get('method')==m and q.get('step')==typ]
     assert sorted(q['rep'] for q in e)==[0,1,2]
     assert all((q['n'],q['raw_hash'],q['k'])==(prof['n'],prof['raw_hash'],prof['k']) for q in e) or typ=='fixed2'
     val=sum(q['wall_ns'] for q in e)/3000;v[typ].append(val);out[typ]+=e[0]['n']
     if typ=='live':checks+=len(e[0]['actions'])
     flat.append(dict(key=x['key'],band=band,method=m,turn=x['turn'],prefix_sha=x['prefix_sha'],variant=typ,k=e[0]['k'],logical=e[0]['n'],us=val))
   stats={q+'_us_check':st.mean(r[q+'_ms'] for r in part)*1000 for q in ['feature','predict','cost','decision']}
   steps=dec[band,m]
   rows.append(dict(band=band,method=m,starts=cnt,**stats,host_read_wait_us_check=st.mean(q['read_ns'] for q in part)/1000,switch_host_us_round=st.mean(sw),checks_round=steps[0],checks_per_1k=steps[1],diag_checks_round=checks/cnt,**{s+'_us':st.mean(t) for s,t in v.items()},live_minus_preset_us=st.mean(v['live'])-st.mean(v['preset']),live_minus_native_us=st.mean(v['live'])-st.mean(v['native']),**{s+'_tok_s':1e6*out[s]/sum(t) for s,t in v.items()}))
 save(d/'T5_controller.csv',rows);save(d/'diagnostic_pairs.csv',flat)
def summarize(d):
 names=js(d/'methods.json');a=read(d/'requests.csv')
 assert len(a)==len({(x['key'],x['rep'],x['method']) for x in a})==384
 traces={r['seq']:r['rounds'] for r in stream(d/'rounds.jsonl.gz')}
 assert set(traces)==set(range(384))
 by={};t=[[] for i in range(7)];dist=[];dec={};per=[]
 for band in ('8K','32K'):
  g={m:[u for u in a if u['method']==m and u['band']==band] for m in 'ABCDEF'}
  by[band]=g
  for m,items in g.items():
   assert len(items)==32
   for r in items:
    assert r['a1_equal']=='1'
    if m!='A':
     v=traces[int(r['seq'])];assert len(v)==int(r['rounds']) and sum(y[2] for y in v)==int(r['decode_n'])
   total=times(items);dur,e=speed(total);base=speed(times(g['B']));ar=speed(times(g['A']))
   def head(i):
    return dict(band=band,method=m,name=names[m],tok_s=dur if i==0 else e,AR_pct=((dur,e)[i]/ar[i]-1)*100,Fixed2_pct=((dur,e)[i]/base[i]-1)*100)
   t[1].append(dict(**head(0),decode_tokens=int(total[0]),decode_s=total[1]/1e9))
   t[2].append(dict(**head(1),mean_ttft_s=(total[3]-total[1])/32e9,mean_request_s=total[3]/32e9,tokens=int(total[2]),length=sum(r['end']=='length' for r in items)))
   for rep in ('1','2'):
    w=speed(times([r for r in items if r['rep']==rep]))
    per.append(dict(band=band,method=m,rep=rep,decode_tok_s=w[0],e2e_tok_s=w[1]))
   v=[y for r in items for y in traces[int(r['seq'])]]
   R=len(v) if v else int(total[0]);K=sum(y[0] for y in v);L=sum(y[1] for y in v);N=int(total[0]);checks=sum(len(y[5]) for y in v)
   t[3].append(dict(band=band,method=m,rounds=R,k=K/R if K else '',L=L/R if K else '',N=N/R,accept_pct=100*L/K if K else '',ms_round=total[1]/1e6/R,ms_token=total[1]/1e6/N))
   if m in 'CDEF':
    dec[band,m]=checks/R,1000*checks/N
    ct=Counter(min(5,y[0]) for y in v)
    t[4].append(dict(band=band,method=m,**{k:100*ct[j]/R for j,k in enumerate(['k1_pct','k2_pct','k3_pct','k4_pct','k5plus_pct'],1)},first_stop_add=sum(y[5][0][1]==1 and y[0]==2 for y in v)))
    for k in range(1,16):
     u=[q for q in v if q[0]==k]
     if u:dist.append(dict(band=band,method=m,k=k,count=len(u),L=sum(y[1] for y in u)/len(u),N=sum(y[2] for y in u)/len(u),accepted=sum(y[1] for y in u),delivered=sum(y[2] for y in u)))
  for m,b in ['CB','DC','EC','FE','FD','FB','DB','EB','CD','CF','DE','DF']:
   t[6]+=list(pair(band,m,b,g))
 for j,k in [(1,'throughput'),(2,'end_to_end'),(3,'speculation'),(4,'depth'),(6,'pairs')]:save(d/f'T{j}_{k}.csv',t[j])
 save(d/'by_depth.csv',dist);save(d/'by_repeat.csv',per)
 controller(d,by,dec)
 print('tables verified',len(a),len(traces))
if __name__=='__main__':summarize(Path(sys.argv[1]))
