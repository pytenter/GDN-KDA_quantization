"""Private read-only queue review, run only after the experiment and score."""
import sys,csv,hashlib,json,re,statistics,time,bisect
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
root,kit,out=map(Path,sys.argv[1:])
def obj(p):
 return json.loads(p.read_bytes())
def rows(p):
 with p.open() as h:return list(csv.DictReader(h))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
 with (out/p).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
assert __debug__ and not out.exists()
site=obj(root/'site.json')
assert site['panel']=='fast' and len(set(site['devices']))==2 and site['plan']==digest(kit/'fast.csv')
summary=obj(root/'ANALYZED.json');audit=obj(root/'QUEUE_AUDITED.json');lock=obj(root/'shortlist.json')
assert summary['qual']==448 and summary['queue']==audit['n']==4736
assert audit['selection']==digest(root/'shortlist.json') and lock['source']==digest(root/'07_tau/audited.json')
assert summary['candidates']==lock['candidates']==[t for t in lock['ranking'] if t!='0.40'][:3]
assert digest(root/'tables/SHA256SUMS')==summary['tables']
seen=set((kit/'data/fast_ids.txt').read_text().splitlines())
assert len(seen)==56
out.mkdir(mode=0o700)
info={'panel':'fast','sampled_models':2,'label':'LocalTau','stages':{},'shortlist':lock['candidates'],'points_error_pct':summary['point_error_pct'],'edge':summary['edge_check']}
events=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
stage_time={}
parse=lambda x:datetime.fromisoformat(x)
for x in events:
 stage_time.setdefault(x['stage'],(parse(x['started']),parse(x['finished'])))
# Include idle gaps and rechecks, do not replace the first real qualification
# window with a later read-only verification of that phase.
stage_time['07_tau']=(stage_time['00_qual'][1],stage_time['07_tau'][1])
stage_time['09_retest']=(stage_time['07_tau'][1],stage_time['09_retest'][1])
observations=defaultdict(list)
for line in (root/'logs/telemetry.jsonl').read_text().splitlines():
 a=json.loads(line)
 if "warning" in a:continue
 for i,dev in enumerate(site['devices']):
  if sum(v.split(',')[0].strip()==dev for v in a['compute-apps'])>1:
   observations[str(i)].append(parse(a['utc']).timestamp())
offset=time.time()-time.monotonic()
epoch_errors=[]
info['phase_replays']=len(events)-3
info['qualified_plus_queue_sec']=(stage_time['09_retest'][1]-stage_time['00_qual'][0]).total_seconds()
units=sorted({r['unit'] for r in rows(kit/'fast.csv')})
assert len(units)==112
public=[]; anonymous={s:i+1 for i,s in enumerate(units)};match={};trace={};check=Counter();plans=set()
graphs=Counter()
for ph,num in [('00_qual',448),('07_tau',3712),('09_retest',1024)]:
 snap=obj(root/ph/'audited.json')
 start,end=stage_time[ph]
 info['stages'][ph]={'count':num,'phase_sec':(end-start).total_seconds(),'per_card':num//2}
 for g in '01':
  p=root/ph/('gpu'+g+'.done.csv')
  assert digest(p)==snap['receipts'][p.name]
  table=rows(p)
  assert len(table)==num//2 and len({r['job_id'] for r in table})==len(table)
  for r in table:
   assert r['audit_ok']==r['ids_equal']=='1' and r['phase']==ph and r['gpu']==g and r['uuid']==site['devices'][int(g)]
   raw=(root/r['raw']).resolve()
   assert raw.is_relative_to(root.resolve()) and digest(raw)==r['receipt_sha256']
   if r['arm']=='ar':assert r['job_id']==r['ref_ar']
   else:
    path=raw.parent.parent
    if path not in plans:
     plans.add(path)
     x=obj(path/'dl-dispatch.json')
     assert x['graphs']==(52 if ph=='09_retest' else 117)
     assert len(x['route'])==x['graphs']//13
     assert all(v==['single104','0.'+k[2:]] for k,v in x['route'].items())
     graphs[ph]+=1
   if ph=='00_qual':continue
   assert r['arm'] in ('ar','single104')
   key=(r['gpu'],r['model'],r['unit'],r['turn'])
   if r['arm']=='ar':match[key]=r
   else:
    base=match[key]
    assert base['job_id']==r['ref_ar']
    for k in ('history_sha256','output_sha256','input_sha256','input_tokens','output_tokens','decode_tokens','stop'):assert r[k]==base[k]
    f=(raw.parent.parent/'rounds'/raw.name)
    datum=obj(raw);assert digest(f)==datum['rounds_sha256']
    chain=obj(f)
    sign=hashlib.sha256()
    for t in chain:
     assert t['graph'] and t['verify_width']==t['k']+1 and 2<=t['k']<=15
     sign.update(json.dumps([t[z] for z in ('k','actions','decisions','accepted','before','after','verify_width')],separators=(',',':')).encode())
    assert len(chain)==int(r['rounds'])
    check['sd']+=1
    check['rounds']+=len(chain)
    pair=(*key,r['tau'])
    if pair in trace:
     check['rechecks']+=1
     if sign.digest()!=trace[pair]:check['changed']+=1
    else:trace[pair]=sign.digest()
   num_id=anonymous[r['unit']]
   group='seen' if r['unit'] in seen else 'added'
   s={k:r[k] for k in ('phase','gpu','model','dataset','turn','arm','tau','block','stop','input_tokens','output_tokens','decode_tokens','decode_seconds','seconds','ttft','rounds','verifies','proposed','accepted','calls')}
   s.update(item=num_id,subset=group,entropy=r['stratum'] if r['dataset'] in ('8K','32K') else '')
   assert s['model'] in ('9B','4B') and s['dataset'] in ('MT','GSM','HE','8K','32K') and s['stop'] in ('length','stop')
   assert s['entropy'] in ('high','low','') and s['block'] in ('AR','A','B','C','R')
   for k in ('input_tokens','output_tokens','decode_tokens','decode_seconds','seconds','ttft','rounds','verifies','proposed','accepted','calls','tau','turn'):
    assert not s[k] or re.fullmatch('[0-9.eE+-]+',s[k])
   t0=raw.stat().st_mtime
   a=obj(raw)
   diff=t0-offset-a['end']
   epoch_errors.append(diff)
   obs=observations[g]
   end=t0 if abs(diff)>1 else a['end']+offset
   begin=end-a['seconds']
   s['shared_samples']=bisect.bisect_right(obs,end)-bisect.bisect_left(obs,begin)
   s['scheduled_shared4']=int(r['model']=='4B' and (ph=='09_retest' or (ph=='07_tau' and (r['dataset'] in ('8K','32K') or (g=='0' and r['block']=='C')))))
   s['near_shared']=int(bisect.bisect_right(obs,end+10.1)>bisect.bisect_left(obs,begin-10.1))
   public.append(s)
assert len(match)==256 and len(anonymous)==112 and len(public)==4736 and check['sd']==4480
assert sum(z['scheduled_shared4'] for z in public)==1192
assert check['rechecks']==768
assert check['changed']==0,check
info.update(ar=256,repeated_sequences=check['rechecks'],trajectory_changes=check['changed'],sd=check['sd'],rounds=check['rounds'],dispatches=dict(graphs))
info.update(mtime_vs_mono_max_s=max(map(abs,epoch_errors)))
groups=sorted({(r['phase'],r['gpu'],r['model'],r['arm']) for r in public})
tab=[]
for st,g,m,a in groups:
 grp=[r for r in public if (r['phase'],r['gpu'],r['model'],r['arm'])==(st,g,m,a)]
 tab.append(dict(stage=st,gpu=g,model=m,method=a,n=len(grp),overlaps=sum(r['shared_samples']>0 for r in grp),nearby=sum(r['near_shared'] for r in grp)))
save('overlap.csv',tab)
save('anonymous.csv',public)
stats=defaultdict(list)
warnings=0;smpl=[];multi=Counter()
for line in (root/'logs/telemetry.jsonl').read_text().splitlines():
 s=json.loads(line);tm=parse(s['utc'])
 if 'warning' in s:warnings+=1;continue
 group=next((k for k,(begin,end) in stage_time.items() if begin<=tm<=end),'other')
 apps=Counter(v.split(',')[0].strip() for v in s['compute-apps'])
 for line in s['gpu']:
  i,ident,mem,util,temp,mhz,pwr,cap=map(str.strip,line.split(','))
  assert ident==site['devices'][int(i)]
  stats[group,i].append((int(mem),float(util),float(temp),float(mhz),float(pwr),apps[ident]))
  if apps[ident]>1:multi[group,i]+=1
 smpl.append(tm)
data=[]
for (ph,i),ls in sorted(stats.items()):
 active=[x for x in ls if x[1]>=80]
 data.append(dict(phase=ph,gpu=i,samples=len(ls),peak_mib=max(x[0] for x in ls),max_c=max(x[2] for x in ls),max_processes=max(x[-1] for x in ls),shared_samples=multi[ph,i],active_samples=len(active),sm_mhz=statistics.mean(x[3] for x in active) if active else '',power_w=statistics.mean(x[4] for x in active) if active else ''))
save('telemetry_summary.csv',data)
info.update(warnings=warnings,max_gap_s=max((b-a).total_seconds() for a,b in zip(smpl,smpl[1:])),shared_samples=sum(multi.values()),telemetry_samples=len(smpl))
(out/'audit.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(info,ensure_ascii=False))
