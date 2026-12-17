"""Revalidate private sealed requests before exporting anonymous measurements."""
from study import *
import gzip,io
prior=W.parent/'gdn_mtp_v3_multiref_20261216_2140'
def csvz(name,rows):
 t=R/(name+'.csv.gz.part')
 with gzip.GzipFile(filename='',mode='wb',fileobj=t.open('wb'),mtime=0,compresslevel=5)as g,io.TextIOWrapper(g,encoding='utf8',newline='')as f:
  w=None
  for row in rows:
   if w is None:w=csv.DictWriter(f,fieldnames=row,lineterminator='\n');w.writeheader()
   w.writerow(row)
 t.replace(R/(name+'.csv.gz'))
def validate(g):
 jobs=read(W/'tasks.json');records=[]
 for job in sorted((W/'out').glob(g+'-*')):
  for s in (job/'SEALED').read_text().splitlines():
   h,p=s.split(None,1);assert sha(job/p)==h
  rec=read(job/'checked.json');assert rec['protocol']==controlhash()
  m=read(job/'manifest.json');t=jobs[job.name]
  assert set(tuple(i) for i in m['executions'])=={(x['key'],x['method'],x['repeat'])for x in map(read,(job/'requests').glob('*.json'))}
  assert m['controller']==sha(W/'config.json')
  for field,fn in [('dispatch','dispatch3'),('policy','decide3'),('features','predict3'),('code_sha256','online3')]:
   assert m[field]==sha(W/'src'/(fn+'.py'))
  assert all(FOLDS[c['key']]['input_sha256']==c['input_sha256']for c in m['cases'])
  assert len(set(v['gpu_uuid']for v in [read(q/'manifest.json')for q in (W/'out').glob('*')if (q/'SEALED').exists() and jobs[q.name]['device']==t['device']]))==1
  rec.update(job=job.name,gpu=m['gpu'],seal=sha(job/'SEALED'),sha=m['code_sha256'],controller_sha=m['controller'],dispatch_sha=m['dispatch'],policy_sha=m['policy'],feature_sha=m['features'],model=m['model'],version=m['sglang'],torch=m['torch'],cuda=m['cuda'],triton=m['triton'])
  if t['phase']=='qualify':rec.update(eager=read(job/'eager-graph.json')['comparisons'],native=len(read(job/'native-vs-segmented.json')['compared']),**{k:v for k,v in read(job/'numeric.json').items() if k.startswith('max_')})
  if t['phase']=='smoke':
   sm=[read(p)for p in (job/'cross').glob('*.json')]
   rec.update(full=sum(z['prefix_kv'] is not None for z in sm),rollback=sum(x.get('rollback_equal',False) for z in sm for x in z['rows']),same=sum(x.get('repeat_equal',False)for z in sm for x in z['rows']))
  records.append(rec)
 save(g+'_audit',records)
def point(g):
 cov=[];off=[];seen=set()
 for d in [0,1]:
  j=dest(g,'highref',d)
  for key in ks(g,d):
   for src in REFS:
    f=request(j,key,src);x,rr=receipt(f,controlhash())
    ref=request(dest(g,'hi',d),key,src)
    if ref.exists():
     a=read(ref);eq=all(a[k]==x[k]for k in ['finish','output_sha256','output_tokens'])
     off.append(dict(key=key,source=src,equal=eq,length=x['output_tokens'],output=x['output_sha256']))
     assert eq
    seen0=set()
    for plan in ALL:
     z=next((r for r in rr if r['before']>=plan),None)
     base=dict(group=g,key=key,fold=FOLDS[key]['fold'],source=src,device=d,plan=plan)
     pos=z['before'] if z else None
     why=x['finish']['type'] if not z else ('shared' if pos in seen0 else ('capacity' if pos>4080 else 'ok'))
     cov.append(dict(**base,generated=pos,offset=pos-plan if pos else None,reason=why,length=len(x['ids'])))
     if why!='ok':continue
     seen0.add(pos)
     blob=read(j/'cross'/f'{g}-{key}-{src}-{pos}.json');block(blob,'highref',controlhash())
     assert blob['generated']==pos and blob['plan'][0]==plan
     for i in [0,1]:
      rows={a['method']:a for a in blob['rows'] if a['repeat']==i}
      big=rows['fixed15'];fx=[rows[k]for k in FX]
      nc=all(b['cand']==big['cand'][:b['k']+1] for b in fx)
      no=all(b['output']==big['output'][:b['n']]for b in fx)
      same_l=all(b['n']==min(b['k']+1,big['n']) for b in fx)
      terminal=any(set(v['output']).intersection(EOS) or pos+v['n']>4096 for v in rows.values())
      for m,a in rows.items():
       k=a['k'];n=next((j for j,t in enumerate(a['output'],1) if t in EOS),a['n'])
       act=a['actions'];dec=a['decisions'];final=dec[-1] if dec else 0
       key0=(key,src,pos,i,m);assert key0 not in seen;seen.add(key0)
       yield dict(**base,generated=pos,rep=i,arm=m,order=a['order'],prefix=blob['prefix'],state=blob['state'],seed=blob['seed_hash'],pages=blob['prefix_pages'],fold_ring=int(blob['ring0'][2]),k=k,N=n,T=a['wall_ns']/1e9,L=min(a['n']-1,n),width=k+1,checks=len(dec),reads=a['reads'],moves='|'.join(map(str,act)),observed='|'.join(map(str,dec)),last_check=final,fill=int(bool(act) and k==final+1 and final<14),forced15=int(final==14 and k==15),candidate=digest(a['cand']),output=digest(a['output'][:n]),terminal=int(terminal),nested=int(nc),compatible=int(no),consistent_L=int(same_l),matched=int(a['cand']==fx[k-1]['cand'] and a['output']==fx[k-1]['output']))
 save(g+'_coverage',cov);save(g+'_on_off',off)
def duplication(ids):
 return 1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/max(1,len(ids)-3) if len(ids)>=4 else 0.
def local(ids):
 # Count tokens covered by two adjacent equal 4-grams or repeated spans up to 32.
 mark=bytearray(len(ids))
 for j in range(4,33):
  for i in range(2*j,len(ids)+1):
   if ids[i-j:i]==ids[i-2*j:i-j]:mark[i-2*j:i]=bytes([1])*(2*j)
 return mark
def band0(n):return 1+int(n>256)+int(n>1024)+int(n>2048)
def natural(g):
 cases=[];parts=[];diff=[];tracks=[];tally=[]
 sel=read(R/f'{g}_chosen.json')
 for key in ks(g):
  ar=read(request(prior/'out'/f"ar-{FOLDS[key]['device']}-0",key,'ar'))
  for r in [0,1]:
   d=(FOLDS[key]['device']+r)%2;job=dest(g,'hi',d,r)
   pair={};tally.append(dict(key=key,rep=r,logical=len(sel[key]),physical=len(set(sel[key].values()))))
   for arm in sorted(set(sel[key].values())):
    x,rr=receipt(request(job,key,arm,r),controlhash());ids=x['ids'];lc=local(ids)
    pair[arm]=x,rr,lc
    base=dict(group=g,key=key,device=d,fold=FOLDS[key]['fold'],rep=r,arm=arm)
    def stats(rows):
     return dict(rounds=len(rows),N=sum(t['after']-t['before'] for t in rows),K=sum(t['k'] for t in rows),accepted=sum(min(t['accepted'],t['after']-t['before']) for t in rows),checks=sum(len(t['decisions'])for t in rows),reads=sum(len(t['actions'])for t in rows),clock=sum(t["wall_ns"]for t in rows)/1e9)
    s=stats(rr);assert s['N']==x['decode_tokens']
    term=int(x['finish']['type']=='length')
    cases.append(dict(**base,**s,input_sha=x['input_sha256'],input_length=x['input_tokens'],out_sha=x['output_sha256'],length=len(ids),stop=x['finish']['type'],cap=term,first=x['first_tokens'],T=x['decode_seconds'],ttft=x['ttft'],seconds=x['seconds'],residual=x['decode_seconds']-s['clock'],dup4=duplication(ids),adj=sum(lc)/len(ids),ar_cap=int(ar['finish']['type']=='length')))
    for ii,t in enumerate(rr):
     tracks.append(dict(**base,i=ii,before=t['before'],after=t['after'],k=t['k'],accepted=t['accepted'],checks=len(t['decisions']),reads=len(t['actions']),ns=t['wall_ns']))
    for sense in ['start','end']:
     count=0
     for (b,),chunk in by([dict(a,b=band0(a['before']+1 if sense=='start' else a['after'])) for a in rr],'b').items():
      st=stats(chunk);count+=st['N'];l,u=chunk[0]['before'],chunk[-1]['after'];assert u-l==st['N']
      parts.append(dict(**base,**st,period=b,anchor=sense,cap=term,dup4=duplication(ids[l:u]),adj=sum(lc[l:u])/st['N']))
     assert count==s['N']
   a,b=pair[A],pair[S];pos=first(a[0]['ids'],b[0]['ids']);v=dict(group=g,key=key,rep=r,first=pos,equal=int(not pos))
   for label,(x,rr,lc) in zip(['A','S'],[a,b]):
    t=next((q for q in rr if q['before']<pos<=q['after']),{})
    v.update({label+'_'+k:val for k,val in dict(before=t.get('before'),width=t.get('verify_width'),already_repeated=int(any(local(x["ids"][:pos-1]))) if pos else None,in_repeat=int(lc[pos-1]) if 0<pos<=len(lc) else None,stop=x['finish']['type'],length=len(x['ids'])).items()})
   diff.append(v)
 save(g+'_requests',cases);save(g+'_segments',parts);save(g+'_divergence',diff);save(g+'_dedup',tally);csvz(g+'_rounds',tracks)
def diag(g):
 cost=[];diags=[]
 for d in [0,1]:
  for f in sorted((dest(g,'cost',d)/'cross').glob('*.json')):
   u=read(f)
   for row in u['rows']:
    cost.append(dict(group=g,key=u['key'],device=d,plan=u['plan'][0],prefix=u['prefix'],m=row['method'],mode=row['variant'],repeat=row['repeat'],equal=row['equal'],k=row['k'],n=row['n'],ms=row['wall_ns']/1e6,events=int(row['events']),sync=row['sync_ns']/1e6,**{'gpu_'+n:sum(e for k,e in row.get('stages',[])if k==n)for n in ['draft_total','feature','predict','target_verify','draft_extend']}))
  for f in sorted((dest(g,'div',d)/'cross').glob('*.json')):
   u=read(f);a,b,*rest=u['rows'];offset=u['divergence']['div']-u['generated']-1
   for x in [b,*rest]:
    w=min(len(x['cand']),len(a['cand']));assert a['cand'][:w]==x['cand'][:w]
    i=min(w-1,offset);diffs=[j for j in range(w) if x['top'][j]!=a['top'][j]]
    diags.append(dict(group=g,key=u['key'],source=u['source'],generated=u['generated'],prefix=u['prefix'],state=u['state'],kv=u['prefix_kv'],k=a['k'],other=x['k'],offset=offset,first_change=diffs[0] if diffs else None,covers=int(i==offset),at_div=int(offset in diffs),margin=a['margin'][i],twin=int(a['k']==x['k']),same_logits=int(a['logits']==x['logits']),same_state=int(a['checkpoint']==x['checkpoint'])))
 save(g+'_cost_raw',cost);save(g+'_width',diags)
def extract(g):
 ok=lambda phase,rep=0:all((dest(g,phase,d,rep)/'SEALED').exists() for d in [0,1])
 validate(g)
 if ok('highref'):
  csvz(g+'_points',point(g))
  old=read(R/(g+'_chosen.json')) if (R/(g+'_chosen.json')).exists() else None
  picks=select(g);assert old is None or picks==old
 if ok('hi',1):natural(g)
 diag(g)
if __name__=='__main__':
 for g in sys.argv[1:] or ('speed32','speed8'):extract(g)
