"""Exercise aggregation exclusively with disposable algebra fixtures. No research record is created."""
from plan_selection import *
import csv,subprocess,gzip,tempfile
with tempfile.TemporaryDirectory()as temp:
 d=Path(temp);(d/'receipts').mkdir()
 for f in ['folds.json','methods.json']:shutil.copyfile(A/f,d/f)
 def store(g,tag,rows):
  with gzip.open(d/'receipts'/(g+'_'+tag+'.csv.gz'),'wt')as f:
   wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 folds=read(d/'folds.json')
 import itertools
 for g in bands:
  klist=[k for k,r in folds.items()if r['group']==g]
  obs=[dict(key=k,device=folds[k]['device']^rep,input=folds[k]['input_sha256'],rep=rep,arm=a,N=9,length=10,first_packet=1,T=1.,seconds=2.,ttft=1.,K=3,rounds=1,cap=0,reads=1,dup4=0.,local=0.,first_vs_ar=0,non_emit=0)for k in klist for rep in [0,1]for a in methods+['ar']]
  store(g,'natural',obs);store(g,'swap',[dict(arm=a,hash_equal=1) for a in methods+['ar']])
  store(g,'segments',[dict(key='sim',arm='lean',anchor='first',lo=1,rounds=1,N=1,K=1,L=1,checks=1,clock=.5)])
  store(g,'milestones',[dict(key='sim',arm='lean',end=256,N=1,T=.5)])
  rows=[dict(key=k,rep=i,source=s,plan=8,prefix='x',state='x',seed='x',pages='x',snapshot='x',arm=a,N=4,T=2.,k=3,L=3,checks=2,reads=2,actions='x',visited='x',terminal=0)for k in klist for i in (0,1)for s in ('v3','lean','svip-tuned')for a in methods]
  store(g,'prefix',rows)
  store(g,'flags',[dict(key=k,plan=8,source=s,a=a,b=b,nested=1,compatible=1,same_candidates=1,same_output=1)for k in klist for s in ('v3','lean','svip-tuned') for a,b in itertools.combinations(methods,2)])
  store(g,'cost',[dict(key='sim',arm=a,plan=64,rep=i,equal=1,events=int(i==3),k=3,N=4,L=3,ms=1.,last=2,reads=1,checks=1,sync_ms=0.1,draft='d',output='o',feature='' if a=='specpp' else .1,predict='' if a=='dv' else .1,draft_total=.1,target_verify=.1,draft_extend=.1,wasted=0,variant=v)for a in methods[:-1] for i in range(4) for v in ('online','device','segment','plain','empty')])
 subprocess.run([sys.executable,str(N/'analysis.py'),str(d),str(d/'tables')],check=True)
 subprocess.run([sys.executable,str(N/'report.py'),str(d)],check=True)
 assert (d/'effects.png').stat().st_size>10000
 assert read(d/'tables/candidate.json')['candidate']=='c4'
 print('synthetic tie / folds / arithmetic tests passed')
