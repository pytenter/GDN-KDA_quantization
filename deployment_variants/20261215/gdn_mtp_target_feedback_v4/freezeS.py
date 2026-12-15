"""Finalize test-size and controller *only* from completed development pairs."""
import pandas as pd,sys
from packageR import entry,export
from prepare import *
from plan import write
def freeze():
    root=Path('report/dev')
    assert read(root/'audit.json')['requests']==768
    df=pd.read_csv(root/'T1.csv').pivot(index='method',columns='group',values='tok_s')
    strong=df.loc[[k for k in df.index if not k.startswith('v4')]].max(0)
    v4=df.loc[[k for k in df.index if k.startswith('v4')]].max(0)
    ratio=v4/strong
    if (ratio>=1.01).all():limit=96
    elif (ratio>=1.01).any():limit=16
    else:limit=8
    ctl=read(Path('fit/devS.json'))
    # Same method for the two length bands. Freeze ordinary and paired regret head.
    pref=(df.loc[['v4residual','v4disagree']]/strong).mean(1).idxmax()
    origin=read(Path('fit/selection/shortlist.json'))
    model=origin['methods'][pref]
    penalty=read(Path('fit/selection')/(model+'-multi-regret.json'))
    base=read(Path('v3/fit/final-controller.json'))
    methods={};joint={};n={}
    for g in DATASETS:
        joint[g]={k:ctl['joint'][g][k] for k in ('v4draft','v4history',pref)}
        joint[g]['v4regret']=entry(penalty,joint[g][pref]['book'],origin['rule'],joint[g][pref]['edge'])
        methods[g]=['fixed5','fixed6','hibana','svip-opt','dloop','dloop-full','v3',base['chosen'][g]['aliases']['static']]+list(joint[g])
        assert len(set(methods[g]))==12
    export(joint,'finalS','selection',methods)
    tasks=read(Path('panel2/tasks.json'));meta=read(Path('panel2/metadata.json'))
    test={}
    for tag,job in tasks.items():
        if job['mode']!='test':continue
        test[tag]=dict(job,keys=[k for k in job['keys'] if meta[k]['idx']<limit])
    for g in DATASETS:
        n[g]=len([k for k,v in meta.items() if v['role']=='test' and v['group']==g and v['idx']<limit])
        for r in range(3):
            a=[k for i in (0,1) for k in test[f'test-r{r}-g{i}']['keys'] if meta[k]['group']==g]
            assert len(a)==len(set(a))==n[g]
    write(Path('fit/test-jobs.json'),test)
    obj=dict(controller=file_hash(Path('fit/finalS.json')),jobs=file_hash(Path('fit/test-jobs.json')),source=file_hash(root/'T1.csv'),best_nonregret=pref,best_feature=model,dev_regret_parent=origin['regret_parent'],changed_parent=bool(pref!=origin['regret_parent']),relative=ratio.to_dict(),max_size=limit,n=n,expected=39*sum(n.values()),methods=methods)
    target=Path('fit/freeze.json')
    if target.exists():assert read(target)==obj
    else:write(target,obj)
    print(obj,flush=True)
if __name__=='__main__':freeze()

