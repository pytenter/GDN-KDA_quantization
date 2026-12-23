from pathlib import Path
import json,csv,os,copy,hashlib,subprocess,sys
from collections import Counter
sys.path.insert(0,'plan')
import check_512 as cp
def digest(b):return hashlib.sha256(b).hexdigest()
def hh(a):return digest(json.dumps(a,sort_keys=True,separators=(',',':')).encode())
def sha(p):return digest(Path(p).read_bytes())
def rd(p):return json.loads(Path(p).read_bytes())
def put(n,x):
 p=Path(n)
 if p.exists():assert rd(p)==x
 else:p.write_text(json.dumps(x,sort_keys=True))
last=Path(os.environ['LAST']);A=Path(os.environ['A'])
import array
Q,_,jobs,checks=cp.plan()
for file,want in [('jobs_512.csv',jobs),('controls_24.csv',checks)]:assert cp.readcsv((Path('plan')/file).read_bytes())==want
assert sha(A/'release4/binding.json')==cp.SHA[cp.CAL+'binding.json']
assert sha(A/'prices.json')==cp.SHA[cp.CAL+'prices.json']
assert sha('binding32.json')==cp.SHA[cp.PREV+'data/4B/binding32.json']
assert sha(last/'delivery/data/4B/requests.csv')==cp.SHA[cp.PREV+'data/4B/requests.csv']
src=rd(last/'config.json');binding=rd(A/'release4/binding.json')
assert sha(A/'two.json')==binding['two'] and binding['base']==sha(last/'config.json')==sha(Path(os.environ['O'])/'config.json')
for g in ('speed8','speed32'):
 m=src['live'][g]['linear11'];q=copy.deepcopy(m);b=binding['bands'][g]
 assert hh(m['heads'])==b['M1']==b['M2'] and hh(m['total'])==b['M1_charge']
 assert m['schedule']==list(range(1,15)) and m['feature']=='F1b' and not m['steps']
 assert src['bounds'][g]['svip-tuned']==0.8623298687114018
 assert src['bounds'][g]['svip-h16']==1.6 and src['bounds'][g]['svip-h24']==2.4
 vector=rd(A/'prices.json')[g]['M2']['charge']
 q['total']={str(i):vector[i-1:] for i in range(1,15)}
 assert hh(q['total'])==b['M2_charge']
 src['live'][g]['linearM211']=q;src['methods'][g].append('linearM211')
assert src==rd(A/'two.json') and src['paper']['alpha']==.9
assert sha(last/'src/online3.py')=='9c11c9cc1b2cf2745643c4a04add7b7802e00bce731431c3330237318ce9988e'
for i in range(2):
 old=rd(last/f'out/test32{i}/manifest.json')
 gpu=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 assert gpu==old['gpu_uuid']==rd(last/f'out/ar32{i}/manifest.json')['gpu_uuid']
 for file,h in rd(last/f'plans/test32{i}.sources')['hashes'].items():
  if file.startswith('src/') and file not in ['src/online3.py','src/paper.py']:assert sha(file)==h,file
x=rd('input-tokens.json')
for q in Q:
 ids=x[q['key']]['input_ids']
 assert len(ids)==int(q['input_tokens']) and digest(array.array('I',ids))==q['input_sha256']
 assert rd('questions.json')[q['key']]['gpu']==int(q['gpu'])
assert max(int(u['input_tokens'])for u in Q)+4112==40672
assert all(u['finite_unchanged'] and not u['new_nonfinite'] for u in rd('shard_check.json')) and len(rd('shard_check.json'))==28
assert sha('fingerprint4.json')==sha(last/'fingerprint4.json') and Path('ops/weight.ok').read_text()==rd('fingerprint4.json')['revision']
print('PASS binding, frozen prices, UUID, inputs, graph sources, prior 224, capacity')
if '--audit' in sys.argv:sys.exit()
r=rd('fit/trained/summary.json');paper=r['selected']
assert r['train_prompts']==128 and r['valid_prompts']==32 and r['seed']==446
assert len(r['scores'])==10 and paper['sha256']==sha('fit/trained/selected.pt')
winner=max(r['scores'],key=lambda z:(z['rate'],-z['D'],-z['h']))
assert (winner['D'],winner['h'])==(paper['D'],paper['h']) and paper['alpha']==.9
os.link('fit/trained/selected.pt','selected.pt') if not Path('selected.pt').exists() else None
assert sha('selected.pt')==paper['sha256']
src['paper']=paper
put('frozen.json',src)
p=Path('src/online3.py')
s=(last/p).read_text()
def patch(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
patch("Path(os.environ['ABL_PANEL'])/'out'/('ar32'","Path(os.environ['LAST'])/'out'/('ar32'")
patch('        spec=None  # No SpecDec++ model in this experiment',"""        assert segments.carry.shape==(1,2560) and segments.carry.dtype==torch.bfloat16
        spec=Predictor.load(config['paper'],segments,Path(os.environ['ABL_PANEL']))
        write(root/'predictor512.json',dict(**config['paper'],carry_dim=segments.carry.shape[-1],start=2,graph=True))""")
patch("                p=spec.model(segments.carry).softmax(-1)[0,1]","""                assert torch.isfinite(segments.carry).all()
                if not active['key'].startswith('warm-'):
                    with open(root/'carry-check.bf16','ab') as file:
                        file.write(segments.carry.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                p=spec.model(segments.carry).softmax(-1)[0,1]""")
# Match the 4B protocol. Bands have distinct S-fast names, never warm an uncaptured rule.
patch('            for method in (methods):',"""            for method in methods:
                if method.startswith('svip-h') and method not in cfg['methods'][g]:continue""")
patch('                method=methods[0]',"                method=next(m for m in methods if m in cfg['methods'][g])")
compile(s,str(p),'exec')
if p.read_text()!=s:
 assert sha(p)==sha(last/p)
 p.write_text(s)
put('binding512.json',dict(old=sha(last/'config.json'),two=binding['two'],new=sha('frozen.json'),paper=paper,heads=binding['bands'],code=sha(p),gpu_same=[True,True],capacity=40750,max_required=40672,device_precheck=True,drift=sha('DRIFT.md')))
print('FROZEN',paper)
