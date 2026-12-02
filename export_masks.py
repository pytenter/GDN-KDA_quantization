"""Machine-readable layer/head masks and all signed candidate scores from the frozen fitting run."""
import argparse
import csv
import gzip
import json
import torch
from plans import assets
from study import ROOT,read,RANDOM_SEEDS

def export(kind):
    base=ROOT/"run"/kind;fit=assets(kind);out=base/"analysis";out.mkdir(exist_ok=True)
    keys=["model","layer","head","method","direction","screen_score","refined_score","DAMP_C","rank","protected_16"]
    masks=[]
    with gzip.open(out/"direction_scores.csv.gz","wt",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for i,layer in fit.items():
            for method,entry in layer.items():
                for h,order in enumerate(entry["order"]):
                    ranks=order.argsort().tolist()
                    shortlist=(dict(zip(entry["shortlist"][h].tolist(),entry["persistent_shortlist_gain"][h].tolist()))
                               if "shortlist" in entry else {})
                    for k in range(len(order)):
                        writer.writerow(dict(model=kind,layer=i,head=h,method=method,direction=k,rank=ranks[k]+1,
                            protected_16=int(ranks[k]<16),screen_score=float(entry["single_pulse_all"][h,k]) if shortlist else "",
                            refined_score=shortlist.get(k,""),DAMP_C=float(entry["score"][h,k]) if "score" in entry else ""))
                    masks.append(dict(layer=i,head=h,method=method,selected=order[:16].tolist(),
                        random={seed:r[h,:16].tolist() for seed,r in entry["random"].items()},
                        sr_power=entry["power_options"][entry["power_ids"][h]] if "power_ids" in entry else None))
    meta=read(base/"fit/masks_frozen.json")
    with gzip.open(out/"selected_masks.json.gz","wt") as f:
        json.dump(dict(fit_documents=meta["fit"],tune_documents=meta["tune"],basis=meta["basis"],rotation_rng=None,
            mask_seeds=RANDOM_SEEDS,entries=masks),f,ensure_ascii=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind");export(p.parse_args().kind)
