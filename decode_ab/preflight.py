"""Compare the actual packed tensors, output and per-step differences before the whole-model test."""
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import torch
import gdn_fast_state, kda_fast_state
import gdn_candidate, kda_candidate
from ling_bench import RequestBank
from mixed import Packed, pack, sylvester
from plans import assets, build, methods
from study import ROOT, digest, read, save_json


def clone(p):
    return Packed(**{f: x.clone() for f, x in vars(p).items()})


def difference(x, y):
    return {"changed": int((x != y).sum()), "n": x.numel(),
            "max_abs": float((x.float() - y.float()).abs().max()) if x.numel() else 0.}


def time_kernels(kind, ref, cand, a, b, initial, drives):
    """Time one layer inside a native CUDA graph. Reset the packed state outside both events."""
    def restore(p):
        for name, value in vars(initial).items():
            getattr(p, name).copy_(value)

    graphs = {}
    for name, codec, state in (("reference", ref, a), ("candidate", cand, b)):
        def step(drive):
            if kind == "gdn":
                return codec.decode(*drive)
            return codec.step(state, drive)
        restore(state)
        step(drives[name][0])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for drive in drives[name]:
                step(drive)
        graphs[name] = (graph, state)
    iterations = 16
    points = []
    for i in range(8):
        row = {}
        for name in (("reference", "candidate") if i % 2 == 0 else ("candidate", "reference")):
            graph, state = graphs[name]
            restore(state)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            row[name] = 1000 * start.elapsed_time(end) / (iterations * len(drives[name]))
        points.append(row)
    return {"microseconds_per_layer": points, "paired_speedup": median(r['reference']/r['candidate'] for r in points),
            "distinct_drives_per_graph": len(drives['reference']), "replays_per_pair": iterations,
            "scope": "one decode layer, packed state and Hadamard/SR kernel only; projection, sampler and norm excluded"}


def run(kind, out, timed=False, sparse_only=False, grouped_only=False):
    torch.manual_seed(2917)
    h = 32 if kind == "gdn" else 16
    model = SimpleNamespace(layers=[0], heads=h, shape=(h,128,128), H=sylvester(128,"cuda"))
    fit, plans = assets(kind), methods(kind)
    if kind == "kda":
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode
        enable_batch_invariant_mode()
        base = ROOT/"run/kda_fused/qualification"
        path = base/"heldout_layer0.pt"
        stamp = read(base/"layer_drives.json")
        assert digest(path) == stamp["file_sha256"]
        d = torch.load(path, map_location="cpu", weights_only=True)
        init = d["state"].cuda()
        fixed = dict(A_log=d["A_log"].cuda().contiguous(), dt_bias=d["dt_bias"].cuda().contiguous(),
                     lower_bound=d["lower_bound"], scale=128**-.5, head_v_dim=128, num_v_heads=h)
        drives = [{**fixed, **{k:v.cuda() for k,v in x.items()}} for x in d["drives"]]
        labels = {"fwht":["H8","H_row_r_16","H_G32_16","H_G32_8","H_row_r_random11939"],
                  "packed":["H_row_r_16","H_G32_16","H_row_r_random11939","DAMP16"],
                  "fold_input":["SR_G32_8","DAMP16"],"fold_full":["SR_G32_8","DAMP16"]}
        labels["fwht_guarded"] = list(labels["fwht"])
        if sparse_only:
            labels = {"fwht_sparse": labels["fwht"]}
        source = stamp
    else:
        init = torch.randn((1,h,128,128),device="cuda") * .2
        drives = []
        loga, bias = torch.randn(h,device="cuda"), torch.randn(h,device="cuda")
        for _ in range(64):
            qkv, a, b = [torch.randn((1,n),device="cuda").bfloat16() for n in (8192,h,h)]
            drives.append((qkv,a,b,loga,bias))
        labels = {"shared_qk":["H8","H_col_16","H_row_c_16","H_col_random11939","H_row_c_random11939"],
                  "packed":["H_col_16","H_row_c_16","H_col_random11939","H_row_c_random11939","DAMP16"],
                  "fold_input":["DAMP16"],"fold_full":["DAMP16"]}
        source = {"fixture_seed":2917,"description":"production shapes with deterministic synthetic inputs"}
        if grouped_only:
            labels = {"shared_group": labels["shared_qk"]}
    result = dict(gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                  source=source,steps=len(drives),rows={})
    for feature, subset in labels.items():
        for label in subset:
            m=plans[label]
            bank=RequestBank(model,m,fit)
            part,basis=bank.parts[0],bank.basis[0]
            fold={"fold_input":1,"fold_full":2}.get(feature,0)
            if kind=="gdn":
                sr=(basis.scale,basis.order) if basis.name=="SR" else None
                ref=gdn_fast_state.LayerState(part,m.basis,model.H,sr)
                gdn_implementation=gdn_candidate
                if feature=="shared_group":
                    import gdn_group_candidate as gdn_implementation
                cand=gdn_implementation.LayerState(part,m.basis,model.H,sr)
                cand.shared,cand.direct,cand.fold=feature=="shared_qk",feature=="packed",fold
                ref.prefill(init)
                cand.prefill(init.gather(2,basis.order[None,:,:,None].expand_as(init)) if fold else init)
                a,b=ref.packed,cand.packed
            else:
                ref=kda_fast_state.CompactLayer(part,basis)
                implementation=kda_candidate
                if feature=="fwht_sparse":
                    import kda_sparse_candidate as implementation
                cand=implementation.CompactLayer(part,basis)
                cand.fast_h,cand.direct,cand.fold={"fwht":1,"fwht_guarded":2,"fwht_sparse":2}.get(feature,0),feature=="packed",fold
                a=pack(basis.state(init),part)
                b=clone(a)
            initial=clone(a) if timed else None
            fixed_drives={"reference":[],"candidate":[]}
            first,changed_steps,totals=None,0,{}
            for step, drive in enumerate(drives,1):
                if kind=="gdn":
                    expected=ref.decode(*drive)
                    qkv=drive[0]
                else:
                    expected=ref.step(a,drive)
                    qkv=drive["mixed_qkv"]
                if fold:
                    v=qkv[0,-h*128:].reshape(h,128).gather(1,basis.order)
                    qkv=torch.cat((qkv[:,:-h*128],v.reshape(1,-1)),dim=1)
                candidate_drive=(qkv,*drive[1:]) if kind=="gdn" else {**drive,"mixed_qkv":qkv}
                got = cand.decode(*candidate_drive) if kind=="gdn" else cand.step(b,candidate_drive)
                if timed and step <= 16:
                    fixed_drives["reference"].append(drive)
                    fixed_drives["candidate"].append(candidate_drive)
                if fold==2:
                    got=got.gather(-1,basis.undo.expand_as(got))
                pairs={"out":(got,expected),**{k:(getattr(b,k),getattr(a,k)) for k in vars(a)}}
                mismatch={k:difference(x,y) for k,(x,y) in pairs.items() if not torch.equal(x,y)}
                if mismatch:
                    changed_steps+=1
                    if first is None:first=dict(step=step,fields=mismatch)
                    for k,v in mismatch.items():totals[k]=totals.get(k,0)+v["changed"]
            result["rows"][feature+"/"+label]=dict(first_difference=first,changed_steps=changed_steps,changed_elements=totals)
            if timed:
                result["rows"][feature+"/"+label]["timing"]=time_kernels(kind,ref,cand,a,b,initial,fixed_drives)
            save_json(out,result)
            print(kind,feature,label,changed_steps,flush=True)


if __name__=="__main__":
    with torch.inference_mode():
        run(sys.argv[1],Path(sys.argv[2]),"--timing" in sys.argv[3:],"--sparse-only" in sys.argv[3:],"--grouped-only" in sys.argv[3:])
