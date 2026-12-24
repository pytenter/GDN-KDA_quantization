"""Additional post hoc audit. Keeps each model, task and card matched, no filtering."""
import csv,sys,math,statistics
from pathlib import Path
p=Path(sys.argv[1]); output=Path(sys.argv[2]);output.mkdir(exist_ok=True)
read=lambda f:list(csv.DictReader(f.open()))
r=sum([read(p/(('card' if (p/'card0.csv').exists() else 'gpu')+str(i)+'.csv'))for i in range(2)],[])
assert len({row['job_id']for row in r})==len(r) and len({row['raw_sha']for row in r})==len(r)
def save(name,rows):
 with (output/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sm(b,f):return sum(float(a[f]) for a in b)
def gain(x):return (x-1)*100
fixed=['fixed'+str(i) for i in range(1,9)]
arms=['dv','specpp','svip-tuned','svip-h16','v3','linearTau11']
stats=[];order=[]
for model in sorted(set(row['model'] for row in r),reverse=True):
 for ds in ['MT','GSM','HE']:
  z=[row for row in r if (row['model'],row['dataset'])==(model,ds)]
  assert len(z)==480
  def get(arm):return [a for a in z if a['method']==arm]
  def key(a):return a['unit'],a['turn']
  def t(b):return sm(b,'decode_seconds')
  def gpu(b,i):return [a for a in b if int(a['gpu'])==i]
  a1={key(a):a for a in get('ar')}
  assert len(a1)==32
  assert all(all(a[k]==a1[key(a)][k] for k in ['input_sha256','output_sha256','stop','gpu','fold','output_tokens','decode_tokens','history_sha256']) and a['ids_equal']=='1' and a['first_tokens']=='1' and abs(float(a['seconds'])-float(a['ttft'])-float(a['decode_seconds']))<1e-8 for a in z)
  assert all(sorted(int(a['slot']) for a in z if key(a)==k and a['method']!='ar')==list(range(1,15)) for k in a1)
  best=min(fixed,key=lambda a:t(get(a)))
  cv=[min(fixed,key=lambda a:t([x for x in get(a) if int(x['fold'])!=f]))for f in range(4)]
  for bk in [best,'CV']:
   b=get(bk) if bk!= 'CV' else [x for x in z if x['method']==cv[int(x['fold'])]]
   def ratio(xx):return math.sqrt(math.prod(xx(gpu(b,i)) for i in range(2)))
   for arm in [bk]+arms:
    c=b if arm==bk else get(arm)
    assert len(c)==len(b)==32
    T=t(c);nr=sm(c,'rounds')
    rows=[]
    for i in [0,1]:
     f,y=gpu(b,i),gpu(c,i)
     assert sm(f,'decode_tokens')==sm(y,'decode_tokens')
     rows.append((sm(f,'rounds')/sm(y,'rounds'),t(y)/t(f)*sm(f,'rounds')/sm(y,'rounds'),t(f)/t(y),sm(f,'seconds')/sm(y,'seconds')))
    delta,wall,net,e2e=[math.sqrt(x*y) for x,y in zip(*rows)]
    assert abs(delta/wall-net)<1e-10
    stats.append(dict(model=model,dataset=ds,baseline=bk,method=arm,folds=' '.join(i[5:] for i in cv),tps=sm(c,'decode_tokens')/T,decode_gain=gain(net),e2e_gain=gain(e2e),per_round_gain=gain(delta),time_per_round_gain=gain(wall),delivered=sm(c,'decode_tokens')/nr,ms=T*1000/nr,avg_k=sm(c,'proposed')/nr,decisions=sm(c,'decisions')/nr,feedback=sm(c,'feedback_reads')/nr,read_wait_ms=sm(c,'sync_ns')/1e6/nr,switch_us=sm(c,'switch_ns')/1e3/nr,rounds=int(nr),slot_mean=sm(c,'slot')/len(c),extra_verifies=int(sm(c,'non_emitting')),gpu0=gain(rows[0][2]),gpu1=gain(rows[1][2])))
    if arm!=bk:
     lookup={key(x):x for x in b}
     for earlier in [True,False]:
      y=[x for x in c if (int(x['slot'])<int(lookup[key(x)]['slot']))==earlier];f=[lookup[key(x)]for x in y]
      order.append(dict(model=model,dataset=ds,baseline=bk,method=arm,earlier=earlier,n=len(y),wins=sum(float(a['decode_seconds'])<float(b1['decode_seconds']) for a,b1 in zip(y,f)),pooled_decode_gain=gain(t(f)/t(y)) if y else ''))
save('audit_rank',stats);save('audit_order',order)
for x in stats:
 if x['baseline']=='CV':print(x['model'],x['dataset'],x['method'],' / '.join('%.3f'%x[j]for j in ['tps','decode_gain','per_round_gain','time_per_round_gain','delivered','ms','avg_k','decisions','feedback','read_wait_ms','switch_us','slot_mean']),x['extra_verifies'])
for x in order:
 if x['method']=='linearTau11' and x['baseline']=='CV':print(x['model'],x['dataset'],x['earlier'],x['n'],x['wins'],round(x['pooled_decode_gain'],3))
