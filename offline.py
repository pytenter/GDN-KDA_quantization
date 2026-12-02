"""Independent held-out 64-step joint rollout with the actual recorded FP drives held fixed."""
import argparse
import csv
import gzip
import torch
import torch.nn.functional as F
from collections import defaultdict
from fit import load_refs
from mechanism import masks,driven_roll,layer_anchor,concentration
from mixed import ValueBasis,sylvester
from plans import assets,methods
from study import ROOT,ANCHORS,FUTURE,digest,save_json,read


def selected(m,bank,heads):
    if not m.n:return torch.empty((heads,0),device="cuda",dtype=torch.long)
    item=bank[m.basis+"_"+m.layout]
    rank=item["random"][m.random_seed] if m.random_seed else item["order"]
    return rank[:,:m.n].cuda()


def transform(d,kind,basis,h,bank):
    if kind=="gdn" and basis=="H":
        return dict(d,s=h.T @ d["s"],k=d["k"]@h,q=d["q"]@h),ValueBasis("I")
    if basis=="SR":
        item=bank["SR_row_g"]
        val=ValueBasis("SR",scale=item["scale"].cuda(),order=item["perm"].cuda())
    else:val=ValueBasis(basis,h)
    # Native fixed drives are recorded before any candidate's V transform.
    return dict(d,s=val.state(d["s"]),v=val.encode_vector(d["v"])),val


def unquantized(d):
    s=d["s"]; output=[]
    for t in range(FUTURE):
        k=d["k"][t]
        s=s*d["a"][t].unsqueeze(-1)
        e=(d["v"][t]-torch.einsum("hk,hkv->hv",k,s))*d["beta"][t,:,None]
        s=s+k[:,:,None]*e[:,None,:]
        output.append(torch.einsum("hk,hkv->hv",d["q"][t],s))
    return torch.stack(output)


@torch.inference_mode()
def main(kind):
    torch.backends.cuda.matmul.allow_tf32=False
    base=ROOT/"run"/kind; bank=assets(kind); docs=load_refs(base/"reference","holdout")
    h=sylvester(128,"cuda");methods_by_layout=defaultdict(list)
    for m in methods(kind).values():
        if m.storage=="packed":methods_by_layout[m.basis,m.layout].append(m)
    geom=torch.load(base/"reference/geometry.pt",weights_only=True,mmap=True,map_location="cpu")
    dest=base/"fixed";dest.mkdir(exist_ok=True,parents=True);seal=digest(base/"fit/masks_frozen.json")
    for doc in docs:
        for anchor in ANCHORS:
            for layer,g in geom.items():
                file=dest/doc["id"]/str(anchor)/f"layer_{layer:02}.json"
                if file.exists():
                    assert read(file)["mask_sha256"]==seal
                    continue
                d=layer_anchor(doc,layer,anchor,FUTURE); heads=d["s"].size(0)
                w=g["weight"].float().cuda(); weight=g["norm"].float().cuda()
                def proj(x):
                    nx=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+g["eps"])*weight
                    gate=F.silu(d["z"]) if kind=="gdn" else torch.sigmoid(d["z"])
                    return (nx*gate).flatten(-2)@w.T
                # For an isolated quantization intervention all methods use the
                # same mathematical FP32 rollout and the same measured out_proj denominator.
                ref=proj(unquantized(d))
                den=d["out"].square().sum(-1).clamp_min(1e-12)
                reproduction=((ref-d["out"]).square().sum(-1)/den)
                recorded=proj(d["core"])
                norm_diff=((recorded-d["out"]).square().sum(-1)/den)
                err={};energy={}
                for (basis,layout),group in methods_by_layout.items():
                    tr,b=transform(d,kind,basis,h,bank[layer])
                    if basis in ("I","H") and basis not in energy:
                        energy[basis]=concentration(tr["s"],kind).tolist()
                    keep=torch.stack([masks(selected(m,bank[layer],heads)) for m in group])
                    core=driven_roll(tr,keep,layout,FUTURE)
                    y=proj(b.decode_vector(core))
                    e=(y-ref).square().sum(-1)/den
                    assert torch.isfinite(e).all()
                    err.update({m.label:value.tolist() for m,value in zip(group,e)})
                save_json(file,dict(document=doc["id"],anchor=anchor,layer=layer,mask_sha256=seal,
                    quantization_energy=[ "total_sse","top16_K_rows_sse","top16_V_cols_sse"],
                    energy_by_head=energy,all_heads_joint_relative_squared_error=err,
                    native_fp32_simulator_vs_measured=reproduction.tolist(),readout_formula_vs_measured=norm_diff.tolist()))
        print("fixed drives",kind,doc["id"],flush=True)
    save_json(dest/"complete.json",dict(masks=seal,documents=[d["id"] for d in docs],anchors=ANCHORS,
        layers=sorted(geom),window=FUTURE,reference="same-drive native FP32 recurrence, measured FP out_proj squared norm"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("gdn","kda"));main(p.parse_args().kind)
