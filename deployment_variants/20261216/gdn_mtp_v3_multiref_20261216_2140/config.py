from common import *
sys.path.insert(0,str(root/'deployment_variants/20261216/gdn_mtp_v3_component_ablation'))
from policy import Rule,fit
cfg=read(R/'config.json');m=read(Z/'manifest.json')
assert sha((R/'config.json').read_bytes())==m['config_hash']
h=lambda x:sha(json.dumps(x,sort_keys=True).encode())
methods={};mapping=dict(zip(arms,'A A-first2 A-S4 A-S10 A-F0 A-C5 F2 B C SVIP-paper SVIP-tuned Top1-threshold'.split()+['Fixed-'+str(i)for i in range(1,16)]))
for g in groups:
 c1=float(fit(Rule('S3',cost='C1'),g,15,-1)['th'])
 cfg['bounds'][g]['topgate']=c1;cfg['kmin']['topgate']=1
 cfg['methods'][g]=arms
 q=cfg['live'][g];assert all(q['lean']['heads']==q[i]['heads'] for i in ('late','stride','noadd','linear'))
 assert all(q['lean']['total']==q[i]['total']for i in ('late','stride','noadd','last'))
 assert q['stats']['heads']==q['double']['heads'] and q['stats']['total']==q['double']['total']
 assert cfg['bounds'][g]['svip-tuned']==0.8623298687114018 and cfg['bounds'][g]['svip-rule']==.09
 methods[g]={i:dict(name=mapping[i],weights=h(q[i]['heads']) if i in q else h(cfg['v3'][g][i]) if i=='v3' else None,cost=h(q[i]['total']) if i in q else None,threshold=cfg['bounds'][g].get(i)) for i in arms}
cfg.update(pilot_main=arms,mr_hi=hi,mr_refs=refs,mr_qa=quality)
store(X/'config.json',cfg);store(Y/'methods.json',dict(by_group=methods,config=sha((X/'config.json').read_bytes()),legacy=m['config_hash'],hashes=read(R/'sources.json')))
for name in ['old','high','gp']:
 plan=read(X/name/'new-test.json')
 tasks={}
 for rep in range(2):
  for dev in [0,1]:
   for phase in ('smoke','div','main','swap','cost','hi','highref','ar','gp','gpar','off'):
    ps=[p for p in plan['prompts'] if (p['device']+rep)%2==dev]
    if phase in ('swap','smoke'):ps=[p for p in ps if p['j']<2]
    if phase=='div':ps=[p for p in ps if p['key'] in read(Y/'P0_divergence.json')]
    tasks[f'{phase}-{dev}-{rep}']=dict(device=dev,rep=rep,mode='test',keys=[p['key'] for p in ps])
 store(X/name/'tasks.json',tasks)
