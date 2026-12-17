from common import *
if __name__=='__main__':
 for n in ['common.py','run.sh','PROTOCOL.md']:shutil.copyfile(D/n,W/n)
 cfg=read(W/'config.json')
 ref=D.parents[2]/'run/gdn_mtp_v3_multiref_20261216_2140'
 old={}
 for k,v in FOLDS.items():
  for m in cfg['mr_refs']:
   r=read(request(ref/'out'/f"hi-{v['device']}-0",k,m))
   old[k+':'+m]=dict(short=digest(r['ids'][:64]),len=min(64,len(r['ids'])),output=r['output_sha256'])
 write(W/'regression.json',old)
 write(W/'old.json',{})
 write(W/'tasks.json',tasks(['speed32','speed8']))
 labels='PROTOCOL.md config.json input-tokens.json new-test.json cpu.json folds.json regression.json common.py run.sh'.split()
 origin=[W/f for f in labels]+sorted((W/'src').glob('*.py'))
 (W/'frozen.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(W))+'\n'for f in origin))
 write(R/'hashes.json',dict(protocol=sha(W/'frozen.sha256'),files={str(f.relative_to(W)):sha(f) for f in origin}))
 print(sha(W/'frozen.sha256'))
