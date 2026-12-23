import os,sys,csv,json,shutil,hashlib,array,subprocess,copy
from pathlib import Path
R=Path(os.environ['ROOT']);os.chdir(R)
P=Path(os.environ['PRE']); O=Path(os.environ['O']); L=Path(os.environ['LAST'])
def rd(p):return json.loads(Path(p).read_bytes())
def dump(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d,sort_keys=True))
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(Path(p).read_bytes())
def hh(a):return digest(json.dumps(a,sort_keys=True,separators=(',',':')).encode())
def ids(x):return digest(array.array('I',x))
def replace(f,old,new):
 s=f.read_text();assert s.count(old)==1,(f,old,s.count(old));f.write_text(s.replace(old,new))
rows=list(csv.DictReader(open('plan/jobs_384.csv',encoding='utf-8-sig')))
B=rd('plan/binding512.json');refs=rd('plan/refs.json');S=rd('static_curves.json')['curves']
assert len(rows)==384 and sha(P/'src/online3.py')==B['code']
assert sha(O/'config.json')=='0ed9f44a08621bc20a589ca5521244a780679d89506c2ef98cec6459ffe522d1'
assert sha(P/'frozen.json')=='ed35208fc9b1a051b195f32a8e5eeee0dd12449e2d521b92ad67790de143d150'
uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert len(uuids)==2
private=rd(P/'input-tokens.json')
for model,H,dim in [('9B',O,4096),('4B',P,2560)]:
 w=R/model; w.mkdir(exist_ok=True)
 mp=dict(M1='linear11',STATIC='linearStatic11',TAU40='linearTau11',NOLOCK='linno',C500='linear')
 if dim==2560:mp.update(M2='linearM211',V3='v3')
 c=rd(H/('frozen.json' if H==P else 'config.json'))
 info=dict(methods=mp,model=model,deploy=sha(P/'src/online3.py'),base=sha(H/('frozen.json' if H==P else 'config.json')),vocab=248320,dim=dim,binding={})
 for g in ['speed8','speed32']:
  q=c['live'][g]['linear11'];b=B['heads'][g]
  assert q==c['live'][g]['linear'] and hh(q['heads'])==b['M1'] and hh(q['total'])==b['M1_charge']
  assert q['feature']=='F1b' and q['schedule']==list(range(1,15)) and not q['steps']
  assert c['v3'][g]['v3']==rd(O/'config.json')['v3'][g]['v3']
  if H==P:
   q2=c['live'][g]['linearM211']; assert q2['heads']==q['heads'] and hh(q2['total'])==b['M2_charge']
  for n in ('linearStatic11','linearTau11','linno'):c['live'][g][n]=copy.deepcopy(q)
  c['live'][g]['linearStatic11']['static']=S[g]['survival']
  tau=c['live'][g]['linearTau11']
  for m,v in tau['total'].items():tau['total'][m]=[v[0]+.4*j for j in range(len(v))]
  for name in list(mp.values()):
   if name!='v3':
    c['kmin'][name]=1
    assert c['groups'][g].get('starts',{}).get(name,1)==1 and name not in c['v3'][g]
  c['methods'][g]=list(mp.values())
  info['binding'][g]={n:{'heads':hh(x['heads']),'charge':hh(x['total']),'slope':x['total']['1'][1]-x['total']['1'][0]} for n,x in c['live'][g].items() if n in mp.values()}
  info['binding'][g].update(static=hh(S[g]),v3=hh(c['v3'][g]['v3']))
 dump(w/'frozen.json',c);dump(w/'methods.json',mp)
 tasks=[x for x in rows if x['model']==model]
 keys={x['key']:x for x in tasks}; assert len(keys)==32
 tok=rd(H/'input-tokens.json'); folds=rd(H/'folds.json')
 plan=rd(H/'new-test.json'); cases={x['key']:x for x in plan['prompts']}
 warm={'speed8':'v3-speed8-080','speed32':'he-speed32-22'} if H==O else {'speed8':'v3-speed8-109','speed32':'he-speed32-28'}
 used=set(keys)|set(warm.values())
 assert not set(keys)&set(warm.values()),(model,set(keys)&set(warm.values()))
 for key in sorted(used):
  u=tok[key]['input_ids'];assert ids(u)==cases[key]['input_sha256']==folds[key]['input_sha256'] and len(u)+4112<=40750
  assert cases[key]['role']!='dev'
  if key in keys:
   t=keys[key]
   assert t['input_sha256']==ids(u) and len(u)==int(t['input_tokens']) and u==private[key]['input_ids']
   assert int(t['fold'])==folds[key]['fold'] and folds[key]['entropy']==t['entropy']
 dump(w/'input-tokens.json',{k:tok[k] for k in used});dump(w/'folds.json',{k:folds[k] for k in used})
 dump(w/'new-test.json',dict(prompts=[cases[k]for k in sorted(used)],archived_manifest=plan['archived_manifest'],revision=plan['revision']))
 allref=[]
 for x in refs[model]:
  k=x['key'];g=folds[k]['group'];gpu=keys[k]['gpu']
  d=O/'out'/x['job'] if H==O else L/'out'/('ar32'+gpu)
  man=rd(d/'manifest.json')
  assert man['gpu_uuid']==uuids[int(gpu)] and man['p0']==dict(fix='aligned2',stage='ar',device=int(gpu)) and man['sglang']=='0.5.19'
  f=d/'requests'/('early:'+g+':'+k+':ar:'+x['repeat']+'.json')
  r=rd(f); assert sha(f)==x['raw_sha'] and r['input_sha256']==x['input_sha256']==keys[k]['input_sha256']
  assert r['method']=='ar' and ids(r['ids'])==x['output_sha256']==r['output_sha256'] and len(r['ids'])==int(x['output_tokens']) and r['finish']['type']==x['stop']
  dump(w/'ref'/gpu/(k+'.json'),r)
  allref.append(dict(key=k,gpu=gpu,source=sha(f),input=x['input_sha256'],output=x['output_sha256'],tokens=len(r['ids']),stop=x['stop']))
 assert len({x['key']for x in allref})==32
 dump(R/'checks'/(model+'_a1.json'),allref)
 print(model,'A1 + controller identity checks passed',flush=True)
 for i,g in enumerate(warm):
  key=warm[g];d=O.parent/'qual/out'/('qa'+str(i)) if H==O else L/'out'/('prear'+str(i))
  ref=rd(next((d/'requests').glob('*:'+key+':ar:*.json')))
  assert ref['input_sha256']==ids(tok[key]['input_ids']) and len(ref['ids'])>=64
  dump(w/'ref'/str(i)/(key+'.json'),ref)
  for tag in ('qual','formal'):
   t=tag+str(i);a=sorted((x for x in tasks if int(x['gpu'])==i),key=lambda x:int(x['card_sequence']))
   jobs=[[x['key'],mp[x['arm']]] for x in a] if tag=='formal' else [[key,n] for n in [*mp.values(),'fixed1','fixed15']]
   jids={x['key']+':'+mp[x['arm']]:x['job_id']for x in a} if tag=='formal' else {k+':'+n:'qual-'+model+'-'+str(i)+'-'+n for k,n in jobs}
   cfg=dict(device=i,band=g,mode='test',rep=0,keys=list(dict.fromkeys(k for k,n in jobs)),methods=list(dict.fromkeys(n for k,n in jobs)),jobs=jobs,job_ids=jids,warm=warm)
   dump(w/'plans'/(t+'.json'),{t:cfg})
 info.update(config=sha(w/'frozen.json'),weight_manifest=sha(R/'checks'/(model+'.sha256')),a1=sha(R/'checks'/(model+'_a1.json')))
 dump(R/'checks'/(model+'_binding.json'),info)
