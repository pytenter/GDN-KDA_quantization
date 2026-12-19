"""Export validated receipts without text, token IDs, logits or paths."""
import json,csv,hashlib,gzip,os,collections,sys,shutil
from pathlib import Path
from runner import h,read,put,rows
from plan import signature,location,valid
def save(p,records):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
def main():
 stamp=signature()
 gate=read('frozen/gate.json');assert gate['signature']==stamp
 dest=Path('results')
 for n in ('protocol.json','panel.csv','gate.json'):shutil.copyfile('frozen/'+n,dest/n)
 jobs=rows('frozen/panel.csv');out=[];ref={};modes=set();epochs=set()
 with gzip.open(dest/'rounds.jsonl.gz','wt') as f:
  for j in jobs:
   if not valid(j,stamp):continue
   p=location(j);a=read(p);meta=read(p.with_suffix('.sha'));epochs.add(meta['dir'])
   t=a['trace'];ar=j['method']=='A';r=[] if ar else t['rounds']
   b=ref.setdefault(j['key'],a)
   assert a['ids']==b['ids'] and a['finish']==b['finish']
   item=dict(j,**{v:a[v] for v in ['n','first_n','decode_n','ttft_ns','decode_ns','total_ns','input_len','output_sha']},
         end=a['finish']['type'],a1_equal=1,receipt_sha=meta['sha'],engine=meta['dir'],rounds=a['n']-1 if ar else len(r),peak=t['peak'],reserved=t['reserved'])
   out.append(item)
   f.write(json.dumps(dict(seq=int(j['seq']),rounds=[[q['k'],q['L'],q['N'],q['before'],q['w'],q.get('actions',[])] for q in r]),separators=(',',':'))+'\n')
 if out:save(dest/'requests.csv',out)
 status=[];diag=[];traces=[];fail=[]
 for d in sorted(Path('ops').iterdir()):
  if not d.is_dir() or not (d/'manifest.json').exists():continue
  m=read(d/'manifest.json');rc=(d/'exit.rc').read_text().strip() if (d/'exit.rc').exists() else ''
  receipt=dict(tag=d.name,exit=rc,sha=h((d/'source.sha').read_bytes()),model=m['block'],mode=m['mode'],splits=m['splits'],gpu=m['gpu'],device=h(m['uuid'].encode()),torch=m['torch'],triton=m['triton'],sglang=m['sglang'],python=m['python'],cuda=m['cuda'],start=m['start'])
  if rc and rc!='0':fail.append(receipt)
  if d.name in epochs or d.name==gate['tag'] or (m['mode']=='diag' and rc=='0'):
   status.append(receipt)
   for name in ['state','graphs','controller']:
    p=d/(name+'.json')
    if p.is_file():put(dest/'runtime'/(d.name+'-'+name+'.json'),read(p))
   sources=read(d/'loaded.json')['sources']
   put(dest/'runtime'/(d.name+'-modules.json'),{k:v['sha256'] for k,v in sources.items()})
   if d.name==gate['tag']:
    for p in d.glob('audit-*.json'):
     a=read(p)
     for b in a['branches']:b.pop('target',None)
     traces.append(a)
    warm=[]
    for p in sorted(d.glob('p2:*.json')):
     x=read(p);warm.append({k:x[k] for k in ('rid','n','input_sha','output_sha','finish','cap')})
    put(dest/'qualification.json',dict(samples=warm,branches=traces))
  if m['mode']=='diag':
   for ok in d.glob('*.ok'):
    for p in d.glob('time-'+ok.stem+'-*.json'):
     x=read(p);assert x['ok']
     diag.append(x)
 if status:
  assert len({m['device'] for m in status})==1
  save(dest/'sessions.csv',status)
 put(dest/'failures.json',fail)
 if diag:
  assert len(set((r['key'],r['turn']) for r in diag))==len(diag)
  with gzip.open(dest/'diagnostics.jsonl.gz','wt') as f:
   for x in sorted(diag,key=lambda q:(q['key'],q['turn'])):f.write(json.dumps(x,separators=(',',':'))+'\n')
 print('validated',len(out),'diagnostics',len(diag),'gate',len(traces))
 if '--partial' not in sys.argv:assert len(out)==384 and len(set(q['key'] for q in diag))==32
if __name__=='__main__':main()
