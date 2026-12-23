from check_raw import DATA,TABLES,save
import csv,datetime as dt,statistics as st
ts={};res=[]
for l in (DATA/'timeline').read_text().splitlines():
 t,op,key,m,*_=l.split()
 if key.startswith('formal'):ts[m,key[-1],op]=dt.datetime.fromisoformat(t).timestamp()
for model in ('9B','4B'):
 for g in '01':
  s=ts[model,g,'start'];e=ts[model,g,'done']
  a=[r for r in csv.reader(open(DATA/'gpu.csv'))if r[1].strip()==g and s<=dt.datetime.strptime(r[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone.utc).timestamp()<=e]
  t=[x for x in a if int(x[3])>80]
  res.append(dict(model=model,gpu=g,samples=len(a),elapsed_s=e-s,peak_sampled_MiB=max(int(x[2]) for x in a),max_temp_C=max(int(x[5]) for x in a),busy_samples=len(t),busy_med_clock_mhz=st.median(float(x[6])for x in t),busy_med_w=st.median(float(x[4])for x in t)))
save(TABLES/'hardware.csv',res)
