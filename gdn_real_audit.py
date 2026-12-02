"""Independent FP32/PyTorch checks on Qwen's real convolution outputs, gates, and state."""
import torch
from mixed import pack, unpack


def compare_step(state, args, original):
    qkv, a, b, log_a, bias = args
    high = state.packed
    shape = (state.heads,128,128)
    before = unpack(high,state.part,shape)
    out, physical = original(state,*args,trace=True)
    # Native scratch is [V,K]; this reference updates the logical [K,V] tensor.
    n = (qkv.numel()//128 - state.heads)//2
    q,k,v=qkv.reshape(-1,128).float().split((n,n,state.heads))
    q,k=[x / torch.sqrt(x.square().sum(-1,keepdim=True)+1e-6) for x in (q,k)]
    if state.basis=="H":
        q,k=q @ state.hadamard,k @ state.hadamard
    elif state.basis=="SR":
        v=state.sr.encode_vector(v)
    q,k=[x.repeat_interleave(state.heads//n,0) for x in (q,k)]
    decay=torch.exp(-torch.exp(log_a.float())*torch.nn.functional.softplus(a.float().flatten()+bias.float()))
    beta=b.float().sigmoid().to(b.dtype).float().flatten()
    aged=before*decay[:,None,None]
    error=(v-(k[:,:,None]*aged).sum(1))*beta[:,None]
    oracle=aged+k[:,:,None]*error[:,None,:]
    core=(oracle*(q*128**-.5)[:,:,None]).sum(1)
    if state.basis=="SR":
        core=state.sr.decode_vector(core)
    true=physical.transpose(1,2)
    error=(true-oracle).abs().max().item()
    rel_state=(true-oracle).norm().item()/max(oracle.norm().item(),1e-12)
    rel_core=(out.float().reshape_as(core)-core).norm().item()/max(core.norm().item(),1e-12)
    assert rel_state<1e-5 and rel_core<.01,(state.basis,state.part.layout,rel_state,rel_core)
    reference=pack(true,state.part)
    for key in ("codes","high","scale"):
        assert torch.equal(getattr(state.packed,key),getattr(reference,key)),key
    return out,(error,rel_state,rel_core)


def model_check(wrapper,tok,ids,model,plans,fit,request_bank,batch_cls):
    from unittest.mock import patch
    from gdn_fast_state import LayerState
    original=LayerState.decode
    rows={}
    for label in ("I8","H8","H_col_16","H_row_c_16","DAMP16"):
        sample={}
        with torch.inference_mode(),request_bank(model,plans[label],fit) as bank:
            batch=batch_cls(wrapper,tok,ids[:96],12)
            batch.extend(ids[:96])
            def checked(state,*args):
                out,errors=compare_step(state,args,original)
                sample.setdefault(bank.layer,[]).append(errors)
                return out
            with patch.object(LayerState,"decode",checked):
                for j in range(4):
                    batch.decode(torch.tensor([ids[96+j]],device="cuda"),96+j)
            bank.check(5)
        assert len(sample)==24 and all(len(values)==4 for values in sample.values())
        rows[label]=dict(layers=24,steps=4,exact_compact_writes=96,
                         max_state_abs=max(e[0] for v in sample.values() for e in v),
                         max_state_relative_l2=max(e[1] for v in sample.values() for e in v),
                         max_core_relative_l2=max(e[2] for v in sample.values() for e in v),
                         by_layer=sample)
    return rows


def question_readouts(base,wrapper,tok,model,plans,fit,request_bank,batch_cls):
    from contextlib import ExitStack
    from endpoint_protocol import ints_sha
    from study import FUTURE,read,save_json,digest
    projection={}
    for name,mod in wrapper.torch_runner.model.named_modules():
        if name.endswith(".linear_attn.out_proj"):
            layer=int(name.split(".layers.")[1].split(".")[0])
            projection[layer]=mod
    assert set(projection)==set(model.layers)
    protocol=read(base/"endpoint_protocol.json")
    @torch.inference_mode()
    def trial(label,prompt,continuation):
        rows=[]
        with request_bank(model,plans[label],fit) as bank,ExitStack() as hooks:
            batch=batch_cls(wrapper,tok,prompt,len(continuation)+1)
            batch.extend(prompt)
            values={}
            for i,proj in projection.items():
                def record(mod,args,out,idx=i):
                    values[idx]=(out[0] if isinstance(out,tuple) else out)[-1].flatten().float()
                h=proj.register_forward_hook(record)
                hooks.callback(h.remove)
            for j,id_ in enumerate(continuation):
                values.clear()
                batch.decode(torch.tensor([id_],device="cuda"),len(prompt)+j)
                rows.append(torch.stack([values[i] for i in model.layers]))
            bank.check(1+len(continuation))
        return torch.stack(rows)
    for ref in sorted((base/"endpoints/formal").glob("*/*/FP/validated.json")):
        q,seed=ref.parents[2].name,int(ref.parents[1].name)
        raw=ref.parent/"result.json";sha=digest(raw)
        assert read(ref)["sha256"]==sha
        ids=read(raw)["output_ids"][:FUTURE];prompt=protocol["cases"][q]["ids"]
        labels=[f.parent.name for f in sorted(ref.parents[1].glob("*/validated.json"))]
        targets=base/"question_replay"/q/str(seed)
        pending=[]
        for label in labels:
            file=targets/(label+".json")
            if not file.exists():pending.append(label)
            else:assert read(file)["fp_endpoint_sha256"]==sha
        if not pending:continue
        fp=trial("FP",prompt,ids)
        for label in pending:
            value=fp if label=="FP" else trial(label,prompt,ids)
            e=(value-fp).square().sum(-1)/fp.square().sum(-1).clamp_min(1e-12)
            assert torch.isfinite(e).all()
            save_json(targets/(label+".json"),dict(question=q,seed=seed,arm=label,steps=len(ids),
                      fp_endpoint_sha256=sha,frozen_mask_sha256=protocol["frozen_masks"],
                      driver_ids_sha256=ints_sha(ids),layers=model.layers,per_step_relative_mse=e.tolist(),
                      mean=float(e.double().mean()),backend="SGLang, same implementation as endpoint"))
