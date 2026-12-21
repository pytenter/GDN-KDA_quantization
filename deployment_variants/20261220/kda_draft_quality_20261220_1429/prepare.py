from pathlib import Path
import json,os,csv,array,hashlib,struct
from safetensors import safe_open
import sys
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as s:
  for b in iter(lambda:s.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(f):return json.load(open(f))
def put(f,d):
 p=Path(f);w=p.with_suffix('.tmp');w.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');w.replace(p)
def rows(f):return list(csv.DictReader(open(f)))
Y=Path(os.environ['SOURCE_RUN']);old=Path(os.environ['P27']);q=Path(os.environ['P2_TARGET'])
base=Path(os.environ['KQA']);A=base/'model-mtp.safetensors'
def tensors(f):
 with safe_open(f,framework='pt',device='cpu') as f1:
  assert len(f1.keys())==403
  with open(f,'rb') as fd:
   n=struct.unpack('<Q',fd.read(8))[0];t=json.loads(fd.read(n));o=8+n
   out={}
   for k in f1.keys():
    assert k.startswith('model.layers.24.')
    u=t[k];i,j=u['data_offsets'];fd.seek(o+i)
    out[k]=[u['shape'],u['dtype'],hashlib.sha256(fd.read(j-i)).hexdigest()]
   return out
def main():
 import shutil
 pts=read(old/'private/inputs.json');meta=rows('fixed/inputs.csv')
 assert len(pts)==len(meta)==32
 for r in meta:
  t=pts[r['key']]
  assert len(t)==int(r['ling_tokens']) and hashlib.sha256(array.array('I',t)).hexdigest()==r['ling_sha256']
 for v in ('inputs.csv','assets.json'):shutil.copyfile('fixed/'+v,'results/'+v)
 shutil.copyfile(old/'private/inputs.json','private/inputs.json')
 expected=read('fixed/manifest.json')
 assert sha(A)==expected['mtp_sha']
 for r in rows('fixed/weights.csv'):
  assert sha(q/r['name'])==r['digest'],r
 shutil.copyfile(Y/'private/checks.log','private/checks.log')
 assert len(Path('private/checks.log').read_text().splitlines())==42
 Path('private/weights.rc').write_text('0\n')
 print('32 verified, target + A verified',flush=True)
def heads():
 t={'A':tensors(A)}
 out={'A':dict(sha=sha(A),count=len(t['A']),identical=403,source='inclusionAI/Ling-3.0-tiny-base',revision='bab7297fa02713af237e378bf21107718b8e0e1a')}
 for label in 'BC':
  p=Path('models')/label
  if not (p/'compatibility.json').exists():continue
  f=p/'model-mtp.safetensors';m=read(p/'compatibility.json')
  assert sha(f)==m['sidecar_sha256']
  assert read(p/'config.json')==read(base/'config.json')
  assert sha(p/'model.safetensors.index.json')==sha(base/'model.safetensors.index.json')
  m1=read(p/'model.safetensors.index.json')['weight_map']
  t[label]=tensors(f)
  assert t[label].keys()==t['A'].keys()=={k for k,v in m1.items() if v==f.name}
  assert all(v[:2]==t['A'][k][:2] for k,v in t[label].items())
  m.update(sha=m['sidecar_sha256'],count=len(t[label]),identical=sum(t['A'][k]==v for k,v in t[label].items()),reuse=next((x for x in t if x!=label and t[label]==t[x]),None))
  out[label]=m
 d=Path('models/D')
 spec=read('fixed/official.json')
 for f,info in spec['files'].items():assert sha(d/f)==info['sha256']
 with safe_open(d/'model.safetensors',framework='pt',device='cpu') as fd:
  selector=[k for k in fd.keys() if k.startswith('ubtree_selector.')]
  assert len(selector)==7 and len(fd.keys())==65
 out['D']=dict(sha=spec['files']['model.safetensors']['sha256'],revision=spec['revision'],source=spec['hf_repo'],count=58,excluded=selector)
 put('results/heads.json',out);put('results/tensor_hashes.json',t)
 print({k:[v['count'],v.get('identical'),v.get('reuse')] for k,v in out.items()})
if __name__=='__main__':globals()[sys.argv[1]]()
