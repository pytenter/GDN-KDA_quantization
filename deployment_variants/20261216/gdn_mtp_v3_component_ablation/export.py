from statistics_v3 import *
import shutil,importlib.util
gpu=u/'gpu';gpu.mkdir(exist_ok=True)
# Export current selection only; hard fail if the CPU model changes.
def export():
 import torch
 torch.set_num_threads(1);sys.path.insert(0,str(root/'run/gdn_mtp_utility_v3/src'));sys.path.insert(0,str(src/'gpu'))
 from live import Live
 from decide3 import Online
 cfg=read(inp/'final-controller.json');cfg.update(live={},bounds={},cpu_checks=[])
 qa=select(csvin(u/'ranking.csv'),15,'A');qb=select(csvin(u/'ranking.csv'),15,'B')
 assert qa==Rule('S3','F1b') and qb==Rule('D2','F2')
 rules={'lean':qa,'double':qb,'every1':Rule('S3'),'every2':Rule('S4')}
 for g in GG:
  ix=I(g);pr=price(g,15,-1);frozen=cfg['v3'][g]
  cfg['v3'][g]={k:frozen[k] for k in ['v3','forced']}
  cfg['live'][g]={};votes={}
  for name,q in rules.items():
   with path(q.feat,15,'all').open('rb') as f:model=pickle.load(f)
   obj=fit(q,g,15,-1)
   sec={m:dict(mu=mu,sd=sd,layers=[[ww,bb]]) for m,(mu,sd,ww,bb) in obj['params'].items()}
   cfg['live'][g][name]=dict(feature=q.feat,heads={m:dict(mu=h['mean'],sd=h['std'],layers=[[h['w'],h['b']]]) for m,h in model['heads'].items() if m in q.schedule()},net=sec,steps=q.steps if q.heads() else [],schedule=q.schedule(),total={m:(pr['c']+pr['delta'][m,1:])[m-1:]*pr['rho'] for m in q.schedule()})
   cfg['kmin'][name]=1
   votes[name]=policy(q,obj['pr'],ix,pred(q.feat,15)[ix],obj['params'])
  chosen=fit(Rule('S3',cost='C2'),g,15,-1)['th']
  cfg['bounds'][g]={'svip-rule':.5**2,'svip-tuned':float(chosen)}
  cfg['methods'][g]=['fixed'+str(pr['depth']),*rules,'v3','forced','svip-rule','svip-tuned']
  for name in cfg['bounds'][g]:cfg['kmin'][name]=1
 cfg=json.loads(json.dumps(cfg,default=lambda a:a.tolist()))
 parity=[]
 for g in GG:
  ix=I(g);buf=torch.zeros(1,15,8);ct=torch.zeros(())
  calls={name:{m:(Online if name in cfg['v3'][g] else Live)(cfg,g,name,m,buf,ct) for m in cfg['live'][g].get(name,{}).get('schedule',range(1,15))} for name in cfg['methods'][g] if not name.startswith('fixed')}
  votes={name:policy(q,fit(q,g,15,-1)['pr'],ix,pred(q.feat,15)[ix],fit(q,g,15,-1)['params']) for name,q in rules.items()}
  for j in np.linspace(0,len(ix)-1,32,dtype=int):
   i=ix[j];buf.copy_(torch.tensor(X[i:i+1]));ct.fill_(int(ctx[i]));expected={}
   for name,call in calls.items():
    expected[name]=[]
    for m,rule in call.items():
     answer=int(rule.value());buf[:,m:]=float('nan');assert int(rule.value())==answer
     buf.copy_(torch.tensor(X[i:i+1]))
     if name in votes:assert answer==votes[name][j,m],(g,name,i,m,answer,votes[name][j,m])
     expected[name].append([m,answer])
   cfg['cpu_checks'].append(dict(group=g,prefix=ds['prefix'][i],ctx=int(ctx[i]),features=X[i].tolist(),rules=expected))
  parity.append(dict(group=g,prefixes=32,all_mask_checks=sum(len(v) for v in calls.values())*32,new_action_checks=sum(len(v) for k,v in calls.items() if k in votes)*32))
 js(gpu/'config.json',cfg);js(w/'cpu_parity.json',parity)
 print(parity,cfg['bounds'])
if __name__=='__main__':export()
