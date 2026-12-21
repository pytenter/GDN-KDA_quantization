"""Create an allowlisted, aggregate-only plus blinded anchor CSV archive on the private host."""
import os,json,sys,shutil,csv,statistics,hashlib,platform
from pathlib import Path
from runner import read,put,rows
from ling_head import sha
from collections import Counter
from score import table
def main():
 folder=Path('private/paired'); out=Path('results');f=read(folder/'config.json')
 check=read('results/data_check.json')
 assert f['train_docs']==512 and f['dev_docs']==64 and f['steps']==256 and f['scope']=='full' and not f['omitted']
 assert sha(folder/'plan.jsonl')==f['schedule_sha']
 plan=[json.loads(x) for x in (folder/'plan.jsonl').read_text().splitlines()]
 assert len(plan)==len(set(n for n,s in plan))==512
 feature=hashlib.sha256()
 for p in sorted(Path('private/features').glob('*.safetensors')):feature.update((p.stem+sha(p)).encode())
 assert feature.hexdigest()==f['feature_sha']
 frozen=None;devloc=None;traces=[];training=[];hashes={}
 for q in ('A','S1','R4'):
  d=folder/q;done=read(d/'done.json')
  dev=rows(d/'dev.csv')
  assert len(dev)==done['dev_only']['starts']
  cur=[(x['doc'],x['first_unknown']) for x in dev]
  if devloc is not None:assert cur==devloc
  devloc=cur
  m=statistics.mean(int(x['L15']) for x in dev)
  assert abs(m-done['dev_only']['mean_L15'])<1e-12
  loss=[]
  if q!='A':
   assert sha(d/'model-mtp.safetensors')==done['sha256']
   if frozen:assert frozen==done['frozen_sha']
   frozen=done['frozen_sha']
   assert done['unchanged_shared_and_bias']
   raw=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()]
   assert len(raw)==512 and done['updates']==256 and sum(x['targets'] for x in raw)==done['labels']==check['labels']
   for j,(a,(name,starts)) in enumerate(zip(raw,plan)):
    assert a['doc']==name and a['micro']==j+1 and a['step']==j//2+1 and a['targets']==len(starts)*4
    assert abs(a['loss']-sum(w*z for z,w in zip(a['ce'],[1,.6,.36,.216]))/2.176)<1e-5
    traces.append(dict(arm=q,**{k:v for k,v in a.items() if k not in ('doc','ce')},**{'ce'+str(i+1):z for i,z in enumerate(a['ce'])}))
    loss.append(a['loss'])
  hashes[q]=done
  training.append(dict(arm=q,updates=done['updates'],labels=done['labels'],trainable=done.get('trainable',0),seconds_with_export=done.get('seconds_incl_export',''),peak_GiB=done['train_peak_bytes']/2**30 if q!='A' else '',mean_ce=statistics.mean(loss) if loss else '',dev_starts=len(dev),dev_mean_L15=m,sha256=done['sha256']))
 table('training.csv',training)
 table('loss.csv',traces)
 put(out/'training.json',dict(arms=hashes,plan=f,frozen_sha=frozen,service_table_sha=sha('private/rope.pt'),reference='5568401d3f48999aed9abccf35287e763782b391',training_code_sha=sha('ops/train_version.sha'),implementation='attachment plus service phase and BF16 norm rounding',optimizer='AdamW betas(.9,.95), eps 1e-8, decay 0, norm clip 1, warmup 13 then cosine'))
 smoke=Path('ops/smoke1-receipts')
 put(out/'smoke.json',{q:read(smoke/q/'done.json') for q in ('S1','R4')})
 shutil.copyfile('ops/train_version.sha',out/'train_sources.sha256')
 copied=['dev_summary.json','reference.json','data.json','features.json','causal.json','data_check.json','locate.json','service.json','service_before_norm.json','gradient.json','training.csv','loss.csv','training.json','train_sources.sha256','smoke.json']
 if 'final' in sys.argv:
  copied+=['native_scores.csv','paired_quality.json','audit.json','quality.csv','effects.csv','conditional.csv','per_question.csv','short_chain.csv']
 if 'speed' in sys.argv:
  copied+=['speed_requests.csv','speed_reps.csv','speed_summary.csv','go_speed.json']
 if 'incremental' in sys.argv:
  copied+=['offline_summary.csv','offline_branches.csv','offline_cost.csv']
 for name in copied:
  assert (out/name).is_file()
  for forbidden in [b'/root/',b'/Users/',b'"ids":',b'"text":',b'"prompt":',b'password',b'BEGIN PRIVATE KEY']:
   assert forbidden not in (out/name).read_bytes(),(name,forbidden)
 with (out/'CHECKSUMS.sha256').open('w') as f:
  for name in copied:print(sha(out/name),name,sep="  ",file=f)
 print(len(copied),'sanitized artifacts')
if __name__=='__main__':main()
