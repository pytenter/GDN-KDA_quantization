from pathlib import Path
import json,os,hashlib,array,csv,shutil,subprocess
def read(p):return json.loads(Path(p).read_bytes())
def put(p,x):Path(p).write_text(json.dumps(x,sort_keys=True))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
X=Path(os.environ['X']);src=X/'tr3';f=X/'fit2';d=Path('collect')
assert Path('ops/weight.ok').read_text()==read('fingerprint4.json')['revision']
assert sha('src/online3.py')=='9c11c9cc1b2cf2745643c4a04add7b7802e00bce731431c3330237318ce9988e'
assert sha('src/paper.py')==sha(f/'paper.py')
assert read(Path(os.environ['M'])/'config.json')['text_config']['hidden_size']==2560
meta=read('new-test.json');a=read(src/'new-test.json')['prompts'];b=meta['prompts']
I=Path(os.environ['O']).parent/'tools/inputs/training.csv'
tr={u['key']:u for u in csv.DictReader(I.open())}
assert len(tr)==len(a)==128 and len(b)==34
for k in ['key','text_sha256','prompt_id','input_sha256']:
 assert not {q[k] for q in a}&{q[k] for q in b}
tokens=read(src/'input-tokens.json')
assert len(tokens)==128
for u in a:
 assert u['role']=='train' and all(str(u[x])==v for x,v in tr[u['key']].items())
 z=tokens[u['key']]['input_ids']
 assert len(z)==u['prompt_tokens'] and len(z)+192+16<=40750 and hashlib.sha256(array.array('I',z)).hexdigest()==u['input_sha256']
meta['prompts']=a
put(d/'new-test.json',meta);put(d/'input-tokens.json',tokens);put(d/'folds.json',{u['key']:u['fold'] for u in a})
for i,g in enumerate(('speed8','speed32')):
 keys=sorted(u['key'] for u in a if u['group']==g)
 assert len(keys)==64
 tag='collect-'+g
 put(d/'plans'/(tag+'.json'),{tag:dict(band=g,rep=0,keys=keys,methods=['force15'],device=i,mode='train',jobs=[[k,'force15']for k in keys])})
s=Path('src/online3.py').read_text()
t=(src/'src/online3.py').read_text()
def patch(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
patch('    dv_history={}', '    lm=[]\n    dv_history={}')
patch('        out=native_mtp(self,ids,pos,fb,*a,**kw)','        if not lm:lm.append(self.lm_head.weight)\n        out=native_mtp(self,ids,pos,fb,*a,**kw)')
patch('                piece(v,v+1,True)','                piece(v,v+1,True)\n                active.setdefault("features",[]).append(segments.carry[0].clone())')
x=t[t.index('        if active.get("features"):'):t.index("        if control.get('state'):")].replace('14,4096','14,2560')
assert 'hs=torch.stack' in x
patch("        if control.get('state'):",x+"        if control.get('state'):")
x=t[t.index('            n=int(out.accept_lens[0])'):t.index('            assert out.can_run_cuda_graph')]
assert 'exposed=' in x
patch('            assert out.can_run_cuda_graph',x+'            assert out.can_run_cuda_graph')
patch('len(ids)+4096+16','len(ids)+192+16')
patch("warm=tokens[{'speed8':'v3-speed8-109','speed32':'he-speed32-28'}[g]]","warm=tokens[cases[0]['key']]")
compile(s,'collect','exec')
(d/'src/online3.py').write_text(s)
shutil.copyfile(src/'src/v3_segments.py',d/'src/v3_segments.py')
paper=(f/'paper.py').read_text().replace('4096','2560')
Path('fit/paper.py').write_text(paper)
Path('src/paper.py').write_text(paper)
s=(f/'train.py').read_text().replace('4096','2560')
# Alpha for Draft & Verify is frozen independently. No DV retuning.
s=s[:s.index('# Measured top-1')] + s[s.index("best=max(summary['scores']"):]
s=s.replace("alpha=max(summary['DV'],key=lambda v:(v['rate'],-v['alpha']))['alpha']","alpha=0.9")
Path('fit/train.py').write_text(s)
Path('fit/fit.sh').write_text((f/'fit.sh').read_text())
put('train_check.json',dict(only_train=128,valid=sum(u['fold']==0 for u in a),overlap=0,hidden=2560,source=sha(I),origin=sha(f/'train.py'),init=sha('config.json'),max_len=max(x['prompt_tokens']for x in a),train_cap=192))
for path,items in [(d,'src/*.py config.json new-test.json input-tokens.json folds.json execute.sh plans/*.json'),(Path('fit'),'train.py paper.py training_price.json fit.sh')]:
 with (path/'frozen.sha256').open('w')as w:
  for pat in items.split():
   for p in sorted(path.glob(pat)):print(sha(p),'',p.relative_to(path),file=w)
for g in ('speed8','speed32'):(d/'plans'/('collect-'+g+'.sha')).write_text(sha(d/'frozen.sha256')+'\n')
print(read('train_check.json'))
