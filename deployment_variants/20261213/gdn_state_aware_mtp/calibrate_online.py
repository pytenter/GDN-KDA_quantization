"""Freeze no-training controllers using the original prompt-disjoint replay."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from dataset import load
from plan import write
from policies import DEPTHS, svip
from prepare import DATASETS, file_hash, read


def calibrate(root,out):
    stage=root/"results/original"
    assert (root/"ops/original.exit").read_text().strip()=="0"
    assert read(stage/"complete.json")["prompts"]==32
    meta,signals=load(root,"original")
    assert len(meta)==288
    keys=np.array([r["key"] for r in meta])
    groups=np.array([r["group"] for r in meta])
    valid=np.array([not r["region"].startswith("edge") and r["stable"] and all(r["nested"]) for r in meta])
    reference=signals["reference"].mean(axis=-1)
    time=signals["seconds"].mean(axis=-1)
    entropy=signals["mtp"][...,3]
    result={}
    for g in DATASETS:
        names=sorted(set(keys[groups==g]),key=lambda k:sha256(("gdn-grouped-state-v1:"+k).encode()).digest())
        assert len(names)==16
        for fold in range(4):
            test=names[fold::4]
            train=valid&(groups==g)&~np.isin(keys,test)
            h,wall,counts=entropy[train],time[train],reference[train]
            costs=wall.mean(axis=0)
            slope,intercept=np.polyfit(np.arange(2,7),costs,1)
            c=max(0.,slope/max(intercept,.001))
            candidates=np.unique(np.r_[0,np.sqrt(np.quantile(np.maximum(0,h[:,2:6]),np.linspace(0,1,41))),30])
            ii=np.arange(len(h))
            def replay(threshold):
                choices=np.array([svip(row,threshold)-3 for row in h])
                return counts[ii,choices].sum()/wall[ii,choices].sum()
            threshold=max(candidates,key=replay)
            for k in test:
                result[k]=dict(group=g,fold=fold,c=float(c),cost=costs.tolist(),
                    svip_h=float(threshold),train_prompts=sorted(set(keys[train])),
                    train_prefixes=int(train.sum()),
                    source_plan_sha256=file_hash(root/"plan-original.json"),
                    source_complete_sha256=file_hash(stage/"complete.json"))
    assert len(result)==32
    write(out,result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    calibrate(a.root,a.output)
