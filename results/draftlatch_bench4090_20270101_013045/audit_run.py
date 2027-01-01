"""CPU receipt cross-check and device/time summary. Never exports answers or UUIDs."""
import sys,json,csv,hashlib,collections,re,math,statistics,datetime
from pathlib import Path
root=Path(sys.argv[1]);op=root.parent;output=Path(sys.argv[2])
output.mkdir(mode=0o700,exist_ok=False)
read=lambda f:json.loads(f.read_bytes())
asdt=lambda t:datetime.datetime.fromisoformat(t).timestamp()
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert read(root/'QUEUE_AUDITED.json')['n']==2148
assert read(root/'ANALYZED.json')['summary']==digest(root/'share/SHA256SUMS')
events=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
assert [e['rows'] for e in events]==[24,708,1416]
def dump(name,rows):
 with (output/name).open('x') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def jsonl(f):
 with f.open() as fd:
  for x in fd:yield json.loads(x)
def col(f):
 with f.open() as fd:return list(csv.DictReader(fd))
def halves(vs):
 assert vs
 return [min(vs),statistics.median(vs),max(vs)]
q=read(root/'site.json');ids=q['devices']; rec={};summ=[];logchecks=[]
flags=list(csv.reader((op/'clocks02.csv').read_text().splitlines(),skipinitialspace=True))
tele=list(jsonl(root/'logs/telemetry.jsonl'))
for e in events:
 phase=e['stage']; hw=[x for x in tele if e['start']<=asdt(x['utc'])<=e['end']]
 for g,m in enumerate(['9B','4B']):
  f=root/phase/f'gpu{g}.done.csv';stats=col(f);assert digest(f)==read(root/phase/'audited.json')['receipts'][f.name]
  total=e['rows']//2;assert len(stats)==total
  arb={};sysinfo=[];clocks=[];temp=[];power=[];memory=[];multi=0;pidseq=[]
  for row in hw:
   gpu=[z.strip() for z in row['gpu'][g].split(',')]
   assert int(gpu[0])==g and gpu[1]==ids[g]
   pids=[v.split(',')[1].strip() for v in row['compute-apps'] if v.split(',')[0].strip()==ids[g]]
   multi+=len(pids)>1
   for p in pids:
    if not pidseq or pidseq[-1]!=p:pidseq.append(p)
   temp.append(int(gpu[4]));memory.append(int(gpu[2]));power.append(float(gpu[6]))
   if int(gpu[3])>=90:clocks.append(int(gpu[5]))
  data=root/'deploy'/m/'out'
  engines=sorted(data.glob(phase+'-*'));assert len(engines)==2
  for path in engines:
   mf=read(path/'manifest.json')
   assert mf['gpu_uuid']==ids[g] and mf['cap']==(128 if phase=='00_qual' else 1024)
   assert read(path/'complete.json')['passed'] and mf['ring']==32 and mf['natural_stop']
   if 'ar' in mf['methods']:assert mf['methods']==['ar']
   else:
    assert set(mf['methods'])=={'single104','svip-tuned'}
    assert read(path/'dl-dispatch.json')['graphs']==13
    assert read(path/'graphs.json')['target_widths']==list(range(2,17))
    assert not (path/'tail-capture.json').exists()
   log=(root/'logs'/(m+'-'+path.name+'.log')).read_text(errors='ignore')
   codes=re.findall(r'^\d{4}-\d{2}-\d{2} [\d:]+ exit (-?\d+)\s*$',log,re.M)
   logchecks.append(dict(phase=phase,gpu=g,model=m,kind='AR' if 'ar' in mf['methods'] else 'SD',exit_records=len(codes),errors=sum(v!='0' for v in codes)))
  for x in stats:
   assert x['uuid']==ids[g] and x['model']==m and int(x['gpu'])==g and x['audit_ok']==x['ids_equal']=='1'
   f=root/x['raw'];assert digest(f)==x['receipt_sha256']
   raw=read(f)
   assert raw['job_id']==x['job_id'] and raw['input_sha256']==x['input_sha256']
   assert int(x['output_tokens'])==len(raw['ids']) and int(x['decode_tokens'])+1==len(raw['ids'])
   assert int(x['cap'])==(128 if phase=='00_qual' else 1024)
   assert x['job_id'] not in rec;rec[x['job_id']]=True
   if x['arm']=='ar':arb[x['unit']]=raw
   else:
    ref=arb[x['unit']]
    assert all(raw[k]==ref[k] for k in ['input_sha256','ids','finish','output_tokens'])
    rounds=f.parent.parent/'rounds'/f.name
    assert digest(rounds)==raw['rounds_sha256']
    steps=read(rounds)
    assert all(t['graph'] and t['verify_width']==t['k']+1 for t in steps)
    assert sum(t['after']-t['before'] for t in steps)==int(x['decode_tokens'])
  assert len(arb)==total//3
  n_distinct=len({z['input_sha256'] for z in arb.values()})
  assert n_distinct==len(arb)-int(phase=='02_holdout')
  if phase=='02_holdout':
   assert arb['RB-00-0932']['input_sha256']==arb['RB-00-2255']['input_sha256']
  def flagdate(t):return datetime.datetime.strptime(t,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()
  ft=[v for v in flags if len(v)==11 and str(g)==v[1] and e['start']<=flagdate(v[0])<=e['end']]
  lo,med,hi=halves(clocks) if clocks else ('','','')
  summ.append(dict(stage=phase,gpu=g,model=m,stage_wall_s=round(e['end']-e['start'],3),requests=total,exact_sd=2*total//3,unique_inputs=n_distinct,tele_samples=len(hw),concurrent=multi,process_runs=len(pidseq),mem_peak_MiB=max(memory),max_C=max(temp),max_W=max(power),active90=len(clocks),min_MHz=lo,median_MHz=med,max_MHz=hi,reason_samples=len(ft),power_cap=sum(t[6]=='Active' for t in ft),slowdown=sum('Active' in t[7:] for t in ft)))
assert len(rec)==2148 and not list((root/'deploy').glob('*/out/*/*.divergence.json'))
dump('runtime.csv',summ);dump('engines.csv',logchecks)
print('PASS',len(rec),'records; SD matches',sum(v['exact_sd'] for v in summ))
