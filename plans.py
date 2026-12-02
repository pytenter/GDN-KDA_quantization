"""Frozen per-layer methods, comparable budgets and a fresh request bank."""
from dataclasses import dataclass
import torch
from models import Boundary
from mixed import Partitions
from study import ROOT,read,digest,RANDOM_SEEDS


@dataclass(frozen=True)
class Method:
    label: str
    basis: str
    layout: str
    n: int
    random_seed: int = 0
    storage: str = "packed"


def methods(kind):
    main="col" if kind=="gdn" else "row_r"
    layouts=(main,"row_c") if kind=="gdn" else (main,)
    plans=[Method("FP","I",main,0,storage="fp32"),Method("I8","I",main,0),Method("H8","H",main,0)]
    for layout in layouts:
        for basis in ("I","H"):
            plans.append(Method(f"{basis}_{layout}_16",basis,layout,16))
        for seed in RANDOM_SEEDS:
            plans.append(Method(f"H_{layout}_random{seed}","H",layout,16,seed))
    if kind=="gdn":
        for layout in layouts:
            for n in (15,17): plans.append(Method(f"H_{layout}_{n}","H",layout,n))
    else:
        plans.extend([Method("H_G32_8","H","row_g",0),Method("H_G32_16","H","row_g",16)])
    plans.extend([Method("SR_G32_8","SR","row_g",0),Method("DAMP16","SR","row_g",16)])
    return {m.label:m for m in plans}


def assets(kind):
    p=ROOT/"run"/kind/"fit"
    sealed=read(p/"masks_frozen.json")
    out={}
    for s,expected in sealed["layers"].items():
        f=p/f"layer_{int(s):02}.pt"
        assert digest(f)==expected
        out[int(s)]=torch.load(f,map_location="cpu",weights_only=True)
    return out


def build(model,m,bank):
    parts,sr={},{}
    for layer in model.layers:
        if m.basis=="SR":
            data=bank[layer]["SR_row_g"]
            sr[layer]=(data["scale"],data["perm"])
        if m.n==0 or m.n==128:
            ids=torch.arange(m.n).expand(model.heads,-1)
        else:
            data=bank[layer][m.basis+"_"+m.layout]
            order=data["random"][m.random_seed] if m.random_seed else data["order"]
            ids=order[:,:m.n]
        parts[layer]=Partitions.make(model.shape,m.layout,ids.to("cuda"),32 if m.layout=="row_g" else 128)
    return parts,sr


def boundary(model,m,bank,recorder=None):
    parts,sr=build(model,m,bank)
    return Boundary(model,m.basis,parts,sr,recorder,m.storage)


def mapped_state(model,b,layer,s):
    if model.kind=="gdn" and b.basis=="H": return model.H.T @ s
    return b.bases[layer].state(s)


def logical_state(model,b,layer,s):
    if model.kind=="gdn" and b.basis=="H": return model.H @ s
    return b.bases[layer].state(s,inverse=True)
