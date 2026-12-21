"""Minimal hand-off from prefix-only target trace to the offline single-chain runner."""
from runner import read,put,rows,h,ids
from pathlib import Path
import os
def main():
 seals=read('raw/A/complete.json')['files']
 assert len(seals)==32
 panel=rows('fixed/panel.csv');manifest={}
 for key in sorted(set(x['key'] for x in panel)):
  p=Path('raw/A')/(key+'.json')
  assert h(p.read_bytes())==seals[key]
  attempt=read(p)['attempt']
  d=Path('ops')/attempt
  profile=read(d/(key+'.capture.json'))
  assert profile['layers']==[4,8,12,16,22]
  contexts=[]
  for x in sorted((v for v in panel if v['key']==key),key=lambda v:int(v['anchor'])):
   start=int(x['anchor'])
   tag=read(d/(f'{key}-{start}-15.seal'))
   assert tag['prefix_sha']==x['prefix_sha'] and int(x['context'])==tag['context']
   contexts.append({k:tag[k] for k in ['context','anchor','prefix_sha','bonus']})
  item=Path('private/context')/(key+'.json')
  put(item,dict(attempt=attempt,starts=contexts,limit=profile['limit'],sha256=profile['sha256']))
  manifest[key]=h(item.read_bytes())
 assert len(manifest)==31
 put('private/context/ready.json',manifest)
if __name__=='__main__':main()
