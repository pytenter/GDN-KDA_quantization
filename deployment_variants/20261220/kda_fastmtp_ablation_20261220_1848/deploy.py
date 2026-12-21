"""Read-only sibling overlays. Verify complete target labels and expected tensor sources."""
from pathlib import Path
import struct,json,hashlib,os,sys
from safetensors import safe_open
from runner import h,ids,read,put,rows
from ling_head import sha,BASE_SHA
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
 src=Path(os.environ['P2_DRAFT']);A=src/'model-mtp.safetensors'
 assert sha(A)==BASE_SHA==read('fixed/manifest.json')['mtp_sha']
 x={'A':tensors(A)}
 import shutil
 from rank_native import get_models
 tr=Path("private/train")
 final,gpu=get_models(tr/"to_native.json")
 assert gpu==os.environ['SPARE_UUID']
 for m in final:
  q=m['tag']
  root=tr/(q+'_s446')
  weight=Path(os.environ['OLD_R4']) if q=='old_R4' else root/A.name
  assert sha(weight)==m['sha']==read(root/'done.json')['metrics']['sha']
  if q!='old_R4':
   backup=Path('private/selected')/q/A.name
   backup.parent.mkdir(exist_ok=True)
   if not backup.exists():
    tmp=backup.with_suffix('.tmp')
    shutil.copyfile(weight,tmp)
    assert sha(tmp)==m['sha']
    tmp.replace(backup)
   assert sha(backup)==m['sha']
  print(q, 'verified', m['sha'])
  table=tensors(weight);assert table.keys()==x['A'].keys()
  for n,u in table.items():
   assert u[:2]==x['A'][n][:2]
   if n.endswith('gate.expert_bias'): assert u==x['A'][n]
  x[q]=table
  p=Path('models')/q;p.mkdir(parents=True,exist_ok=True)
  for f in src.iterdir():
   if not f.is_file():continue
   dst=p/f.name;source=weight if f.name==A.name else f
   if not dst.exists():dst.symlink_to(source.resolve(strict=True))
   assert dst.samefile(source)
  assert sum(x['A'][k]!=table[k] for k in table)>0
 put('results/tensor_hashes.json',x)
 ar=Path('raw/AR');old=Path(os.environ['SOURCE_RUN']).parent/'kda_draft_quality_20261220_1429/raw/AR'
 if not ar.exists():ar.symlink_to(old,target_is_directory=True)
 assert ar.samefile(old)
 tar=read(ar/'complete.json')
 assert len(tar['files'])==32
 inputs=read('private/inputs.json')
 for key,filehash in tar['files'].items():
  f=ar/(key+'.json');doc=read(f)
  assert sha(f)==filehash and ids(doc['ids'])==doc['output_sha'] and ids(inputs[key])==doc['input_sha']
 for q in x:(Path('raw')/q).mkdir(exist_ok=True)
 print('ready',list(x))
if __name__=='__main__':main()
