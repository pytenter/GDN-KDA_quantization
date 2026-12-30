import csv,gzip,json,sys
from statistics import mean,median,geometric_mean as gm
from pathlib import Path
from collections import defaultdict,Counter
def write(name,ds):
 with open(name,'w') as f:
  w=csv.DictWriter(f,fieldnames=ds[0]);w.writeheader();w.writerows(ds)
def get(m):
 return [json.loads(line)for line in gzip.open(m+'_time.jsonl.gz')]
def durations(r):
 times=defaultdict(list)
 for lab,a,b,t,s in r['times']:times[lab].append((a,b,t,s))
 assert {s for _,_,_,_,s in r['times']}=={0}
 def gpu(k):return times[k][-1][2]
 def cpu(k):return times[k][-1][0]
 def span(k):
  return sum(y[2]-x[2] for x,y in zip(times[k+'+'],times[k+'-']))
 end=gpu('draft_segment-' if r['k']>1 else 'seed-')
 tg=gpu('target_verify_graph+')
 t0=gpu('forward+')
 sp=gpu('seed-')
 assert len(times['draft_segment+'])==r['k']-1
 assert len(times['target_verify_graph+'])==1 and len(times['draft_extend_graph+'])==1
 assert len(times['predict+'])==len(times['feature+'])==len(r['reads'])
 assert r['k']>0
 tlast=times['predict-'][-1][2]
 wait=sum(b-a for a,b in r['reads'])
 before=sum(max(0,min(t0,b)-a) for a,b in r['reads'])
 stalls=sum(max(0,stage[2]-head[2]) for head,stage in zip(times['predict-'],times['draft_segment+']))
 return dict(model=r['model'],task=r['task'],method=r['method'],ix=r['ix'],start=r['start'],k=r['k'],accepted=r['accepted'],n=r['n'],
    calls=len(r['reads']),wall_stream=gpu('forward-')-t0,scalar_cpu=wait,wait_before_forward=before,later_read=r['reads'][-1][1]-r['reads'][-1][0],cpu_start_before_last=end-cpu('target_verify_graph+'),
    cpu_prep=cpu('target_verify_graph+')-cpu('draft_total-'),cpu_return=r['reads'][-1][1]-tlast,ready_to_launch=stalls,lastgap=tg-end,
    seed=sp-t0,partial=end-sp,mtp=span('draft_segment'),ctrl=end-sp-span('draft_segment'),first_decision=times['predict-'][0][2]-times['feature+'][0][2],feature=span('feature'),predict=span('predict'),
    target=span('target_verify_graph'),commit_ext=gpu('draft_extend_graph+')-gpu('target_verify_graph-'),extend=span('draft_extend_graph'),tail=gpu('forward-')-gpu('draft_extend_graph-'))
V,S,P,W='svip-tuned','dl40','dlpipe','dlwait'
def sel(z,**kw):return [x for x in z if all(x[k]==v for k,v in kw.items())]
def total(z,k):return sum(float(x[k]) for x in z)
def rate(z):return total(z,'decode')/total(z,'sec')
def cost(z):return total(z,'sec')*1000/total(z,'rounds')
def analyze(m):
 d0=list(csv.DictReader(open(m+'_requests.csv')))
 d=[r for r in d0 if int(r['rep'])>0]
 assert len(d)==36 and len({(r['task'],r['method'],r['rep']) for r in d})==36
 old=sel(list(csv.DictReader(open('prior.csv'))),model=m)
 for x in d:
  y,=sel(old,task=x['task'],arm='Vold' if x['method']==V else 'Kold')
  assert all(x[q]==y[q] for q in ['decode','rounds','k','accepted'])
 t=get(m)
 z=[durations(x) for x in t]
 print(m,'trace clock uncertainty us',max(max(q['cal'][:2]) for q in t)/2)
 write(m+'_events_us.csv',z)
 rows=[];gaps=[];by=[]
 for task in ['all','GSM','HE','MT']:
  j=old if task=='all' else sel(old,task=task)
  ov=sel(j,arm='Vold');ok=sel(j,arm='Kold')
  for rep in ['all','1','2','3']:
   f=d if task=='all' else sel(d,task=task)
   if rep!='all':f=sel(f,rep=rep)
   v,s,p,w=(sel(f,method=a) for a in (V,S,P,W))
   for a in [v,s,p,w]:
    rows.append(dict(model=m,task=task,rep=rep,method=a[0]['method'],decode=int(total(a,'decode')),rounds=int(total(a,'rounds')),tps=rate(a),round_ms=cost(a),n=total(a,'decode')/total(a,'rounds'),k=total(a,'k')/total(a,'rounds'),reads=total(a,'calls')/total(a,'rounds'),sync=total(a,'sync_ms')/total(a,'rounds'),gain_v=100*(rate(a)/rate(v)-1)))
   r=dict(model=m,task=task,rep=rep,old_V=rate(ov),old_K=rate(ok),old_gain_pct=100*(rate(ok)/rate(ov)-1),now_gain_pct=100*(rate(s)/rate(v)-1),pipe_gain_pct=100*(rate(p)/rate(v)-1),pipe_vs_s_pct=100*(rate(p)/rate(s)-1),extra_us=(cost(w)-cost(s))*1e3,per_extra_us=1e6*(total(w,'sec')-total(s,'sec'))/total(w,'extra'),pipe_save_us=(cost(s)-cost(p))*1e3,need_us=(cost(s)-cost(ok)*cost(v)/cost(ov))*1e3,v_delta=cost(v)-cost(ov),s_delta=cost(s)-cost(ok))
   gaps.append(r)
   if task=='all' or rep=='all':print(task,rep,' '.join(f'{u:.3f}' for u in list(r.values())[3:]))
 write(m+'_throughput.csv',rows);write(m+'_paired_deltas.csv',gaps)
 for a in [V,S,P,W]:
  w=sel(z,method=a)
  for bucket,cut in [('all',w),('1',[r for r in w if r['k']==1]),('2-14',[r for r in w if 2<=r['k']<=14]),('15',[r for r in w if r['k']==15])]:
   if not cut:continue
   r=dict(model=m,method=a,bucket=bucket,count=len(cut))
   for f in ('calls','k','n','lastgap','cpu_prep','cpu_start_before_last','scalar_cpu','wait_before_forward','mtp','ctrl','target','extend','feature','predict','ready_to_launch'):
    r[f+'_med']=median(x[f] for x in cut);r[f+'_mean']=mean(x[f] for x in cut)
   by.append(r)
   if bucket=='2-14':print(a,len(cut),'med.gap %.3f prep %.3f early %.3f'%(r['lastgap_med'],r['cpu_prep_med'],r['cpu_start_before_last_med']))
  print(a,'wait %.3f prior %.3f ctrl %.3f mtp %.3f'%tuple(mean(x[q]for x in w)for q in ['scalar_cpu','wait_before_forward','ctrl','mtp']))
 write(m+'_boundary.csv',by)
 pairs=list(csv.DictReader(open(m+'_paired.csv')))
 print('prefix',len(pairs),'same candidates',sum(r['same_chain']=='1' for r in pairs))
 for k in ['all','MT','HE','GSM']:
  x=[r for r in pairs if r['kV']=='1' and k in (r['task'],'all')]
  print(k,len(x),sum(r['nS']==r['nV']for r in x),'delta tokens',sum(int(r['nS'])-int(r['nV']) for r in x))
if __name__=='__main__':
 for m in sys.argv[1:] or ['9B','4B']:analyze(m)
