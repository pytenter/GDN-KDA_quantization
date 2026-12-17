from pathlib import Path
import json,os,sys,numpy as np,torch,importlib.util
D=Path(__file__).resolve().parent;root=D.parents[2];W=root/'run'/D.name
sys.path.insert(0,str(W/'src'))
from reference import decision
from live import Live
from paired_deep import output_limit
from decide3 import Online
cfg=json.loads((W/'config.json').read_bytes())
old=root/'run/gdn_mtp_v3_multiref_20261216_2140'
spec=importlib.util.spec_from_file_location('earlier',old/'src/reference.py');earlier=importlib.util.module_from_spec(spec);spec.loader.exec_module(earlier)
prev=json.loads((old/'config.json').read_bytes())
cnt=0;ext=0
for row in cfg['cpu_checks']:
 g=row['group']
 for name in ['lean','v3','svip-tuned']:
  for m in range(1,15):
   assert decision(cfg,g,name,m,row['features'])[0]==earlier.decision(prev,g,name,m,row['features'])[0];cnt+=1
for g in cfg['groups']:
 for hit in [1,2,3,13,14,15,16]:
  seq=torch.zeros(1,15,8);seq[:,hit-1:,4]=1.
  for name,expected in zip(['svip-tuned','svip-plus','svip-min2','svip-min3'],[min(hit,15),min(hit+1,15),min(15,max(2,hit)),min(15,max(3,hit))]):
   for m in range(1,15):
    ref=decision(cfg,g,name,m,seq[0].numpy())[0]
    a=int(Live(cfg,g,name,m,seq,None).value());assert a==ref
    if a>0:break
   assert a==expected and m==min(hit,14);ext+=1
for v,r,expected in [([1,248044,3],3,([1,248044],'eos')),([1,2,3],2,([1,2],'length')),([1,2],3,([1,2],None))]:
 assert output_limit(v,r,(248044,248046))==expected
print('A/C/S regression',cnt,'entropy boundaries',ext,'EOS/cap 3 passed')
