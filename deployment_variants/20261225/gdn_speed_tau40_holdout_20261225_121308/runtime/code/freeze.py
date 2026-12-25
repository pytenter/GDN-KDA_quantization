from pathlib import Path
import os,hashlib,json,subprocess,sys,importlib.metadata as im
from build import R,O,get,sha,put
assert (R/'checks/weights.ok').exists()
files=list(get(R/'checks/runner.json'))+['checks/runner.json','queue.json','jobs.csv','selection.csv','private/inputs.json','identity.json','history.json','ops/origin','private/selected.json','seal.json']
q=get(R/'queue.json')
ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
prev=get(O/'manifest.private.json')
assert prev['devices']==ids and q['physical']==1024
models={}
for m in ['9B','4B']:
 w=R/'deploy'/m
 files+=['deploy/'+m+'/checksums']+[str(p.relative_to(R)) for p in (w/'plans').glob('*.sha')]
 cfg=get(w/'frozen.json')
 base=Path(os.environ['V'])/'models/Qwen3.5-9B' if m=='9B' else Path(os.environ['M'])
 weights=O/'repo/results/gdn_ablation384_20261223_1607/data'/(m+'.sha256')
 models[m]=dict(model=get(w/'new-test.json')['archived_manifest']['model'],template={p.name:sha(p) for p in base.iterdir() if 'tokenizer' in p.name or 'template' in p.name},weights=weights.read_text().splitlines(),config=sha(w/'frozen.json'),source=sha(O/'deploy/P2'/m/'frozen.json'),spec=cfg['paper'],mtp=prev['models'][m]['mtp'])
assert im.version('sglang').startswith('0.5.19')
assert not (R/'protocol.json').exists()
put(R/'protocol.json',dict(run_id=R.name,origin=O.name,base=q['base'],devices=ids,models=models,inputs=q,files={f:sha(R/f) for f in sorted(files)},runtime={k:im.version(k) for k in ['sglang','numpy','torch','transformers','triton']},python=sys.version,base_script=sha(Path((R/'ops/origin').read_text().strip())/'base.sh'),sampler=dict(max_tokens=4096,seed=1,temperature=0,top_k=1,thinking=False,eos='natural'),path=dict(group='speed8/speed32',ar='aligned2',tp=1,batch=1,cache='full BF16',target='FP32 GDN',ring=32,splits=32,controller='8-way frozen, TAU40 F1b tau=.4, kmax=15',kmax=15),stats=dict(seed=446,B=50000,units='paired by subject, stratify GPU, length quartile within band, equal GPU weight, no fitting, four primary TAU40 vs Fixed tests using 98.75% intervals')))
print('sealed',sha(R/'protocol.json'))
