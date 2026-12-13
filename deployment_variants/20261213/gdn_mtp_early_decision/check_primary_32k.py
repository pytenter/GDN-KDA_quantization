"""Check a single frozen length panel using replay timing and fixed policy."""

from argparse import ArgumentParser
from pathlib import Path

from corpus import Data
from fit_early import SEEDS,Linear,features
from plan import write
from policy_early import actions,stat
from prepare import file_hash,read
from statistics_early import cluster,gains,seed_average,summarize


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("dense",type=Path)
    p.add_argument("--panel",choices=("primary","full"),default="primary")
    p.add_argument("--group",choices=("speed8","speed32"),default="speed32")
    a=p.parse_args()
    root=a.root
    d=Data(root,a.archive,a.dense,True,allow_partial=True)
    files=root/"fit"
    decision=files/"decision.json"
    decision_hash=file_hash(decision)
    config=read(decision)
    plan=root/"new-test.json"
    assert config["test_plan_sha256"]==file_hash(plan)
    allowed={p["key"] for p in read(plan)["prompts"]
             if p["group"]==a.group and (a.panel=="full" or p["online_priority"])}
    assert len(allowed)==(64 if a.panel=="full" else 32) and allowed<=d.prompts.keys()
    mask=(d.group==a.group)&(d.role=="test")&[k in allowed for k in d.key]
    y=d.c["y"][mask]
    w,codes=cluster(d.key[mask])
    archive=read(files/"frozen"/"manifest.json")
    result=[]
    prior=None
    for m in range(7):
        predicted=[]
        for seed in SEEDS:
            file=files/"frozen"/f"base{m}-{seed}.json"
            assert archive["weights"][file.name]==file_hash(file)
            proc=read(file)
            x,_=features(d,m,"base",seed,pca=proc["pca"])
            predicted.append(Linear.restore(proc["model"]).predict(x[mask])[:,6])
        distribution,by_seed=seed_average(predicted,y[:,6],codes,w)
        result.append(dict(m=m,metrics=summarize(distribution),by_seed=by_seed,
                           improvement=summarize(gains(prior,distribution)) if prior is not None else {}))
        prior=distribution
    independent={}
    for m in range(1,7):
        x,_=features(d,m,"F",config["seed"])
        independent[m]=Linear.restore(config["models"][str(m)]["model"]).predict(x[mask])
    group=config["groups"][a.group]
    selected=actions(group,config["overhead"][a.group],d.c["s"][mask],d.c["q"][mask],independent)
    scores,_=stat(d,mask,selected)
    assert decision_hash==file_hash(decision)
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    grade=a.group.removeprefix("speed")
    stem=f"independent-{grade}k-"+("full-replay" if a.panel=="full" else "primary-check")
    write(out/(stem+".json"),dict(
        scope=f"frozen {len(allowed)} independent {grade}K prompts, same-prefix replay",
        expected_prompts=len(allowed),strict_prompts=len(set(d.key[mask])),prefixes=len(y),
        controller_sha256=decision_hash,test_plan_sha256=file_hash(plan),target="Y7",
        prediction=result,simulated_policy=scores,online=False))
    print("EARLY_INDEPENDENT_PRIMARY_CHECK",len(y),scores["methods"]["single"]["net"],flush=True)


if __name__=="__main__":
    main()
