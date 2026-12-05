"""Fixed-token and per-request evidence shared by the two stage-0 launchers."""
import hashlib
import os
from pathlib import Path
import torch
from study import digest, read, save_json
from endpoint_protocol import content_sha, ints_sha

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["STAGE0_OUT"])
KIND=os.environ["STAGE0_MODEL"]
SLOT=os.environ["STAGE0_SLOT"]
UUID=os.environ["STAGE0_UUID"]
LABELS={"gdn":{"I8":"0A","H8":"0B"},"kda":{"I8":"0C","H8":"0D"}}[KIND]
MILESTONES=(0,1,15,16,17,31,32,33)


def file_identity():
    return {name:digest(HERE/name) for name in
            ("formal.py","audit.py","fixture.py","window_kernel.py",KIND+"_window.py","launch.py")}


def fingerprint(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def checked_parent(runtime):
    fixture=read(OUT/"fixture.json")
    src=file_identity()
    assert fixture["gpu"]==UUID==runtime["gpu"] and fixture["passed"]
    assert all(src[n]==h for n,h in fixture["sources"].items())
    assert all(x["steps"]==33 for x in fixture["checks"].values())
    assert runtime["pool"]["old_storage_released"] and not runtime["pool"]["permanent_marker_bytes"]
    return dict(parent_backend=runtime["backend_id"],gpu=UUID,sources=src,fixture_sha256=digest(OUT/"fixture.json"),
                protocol_sha256=digest(OUT/"endpoint_protocol.json"),model_index=runtime.get(
                    "weight_index_sha256",runtime.get("model_index_sha256")),window=16)


def state_proof(bank):
    if KIND=="gdn":
        packed={i:c.packed for i,c in bank.codecs.items()}
    else:
        packed=bank.values
    return {str(i):(fingerprint(p.codes),fingerprint(p.scale)) for i,p in packed.items()}


@torch.inference_mode()
def fixed(wrapper,tok,model,fit,method,bank_class,ids):
    if KIND=="gdn":
        import gdn_sglang as eager
        sampler=eager.official()
        sampler.setup_seed(1)
        warpers=sampler.build_warpers()
        rng=torch.Generator(device="cuda").manual_seed(1)
    else:
        from kda_fused_audit import FixedBatch
    rows=[]
    with bank_class(model,method,fit) as bank:
        if KIND=="gdn":
            batch=eager.Batch(wrapper,tok,ids[:96],160)
            logits=batch.extend(ids[:96])
            seen=torch.zeros_like(logits,dtype=torch.bool)
        else:
            batch=FixedBatch(wrapper,tok,ids[:96])
            sampled,logits=batch.extend()
        for j in range(34):
            assert torch.isfinite(logits).all(), (method.label,j)
            if KIND=="gdn":
                sampled,_=sampler.sample_next(warpers,logits,seen,rng)
            row=dict(step=j,logits=fingerprint(logits),sampled=int(sampled.item()))
            if j in MILESTONES:
                row["base"]=state_proof(bank)
                row["conv"]=[fingerprint(t) for t in wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache.conv]
            rows.append(row)
            if j==33:
                break
            if KIND=="gdn":
                drive=torch.tensor([[ids[96+j]]],device="cuda",dtype=torch.int64)
                seen.scatter_(1,drive,True)
                logits=batch.decode(drive.flatten(),96+j)
            else:
                sampled,logits=batch.decode(ids[96+j])
        if KIND=="gdn":
            bank.check(34)
        assert all(bank.reads[i]==33 and bank.writes[i]==34 for i in model.layers)
    return rows


def qualify(wrapper,tok,model,fit,runtime,reference,production):
    from plans import methods
    from study import panel
    identity=checked_parent(runtime)
    doc=next(d for d in panel() if d["role"]=="holdout")
    ids=tok(doc["text"],add_special_tokens=False).input_ids[:129]
    assert len(ids)==129
    positions={}
    for name,label in LABELS.items():
        method=methods(KIND)[name]
        expect=reference(wrapper,tok,model,fit,method,ids)
        got=production(wrapper,tok,model,fit,method,ids)
        for a,b in zip(expect,got):
            if a!=b:
                save_json(OUT/"difference.json",dict(method=label,step=a["step"],dense=a,graph=b))
                raise ValueError(("real-model W16 reference/graph difference",label,a["step"]))
        for j,prev in ((1,0),(15,0),(17,16),(31,16),(33,32)):
            assert got[j]["base"]==got[prev]["base"], (label,j,prev)
        for j,prev in ((16,0),(32,16)):
            assert all(a!=got[prev]["base"][i] for i,a in got[j]["base"].items()), (label,j)
        positions[label]=got
        print("real-token W16 dense/graph matched",label,len(got),flush=True)
    save_json(OUT/"positions.json",dict(document=doc["id"],document_sha=doc["sha"],token_ids_sha=ints_sha(ids),
              holds=MILESTONES,positions=positions))
    save_json(OUT/"qualified.json",dict(identity=identity,positions_sha256=digest(OUT/"positions.json"),
              real_model=True,layers=len(model.layers),steps=33))


def verified(kind,mode,jobs,parent,produce,output_base=None):
    import generate
    assert kind==KIND and mode=="formal" and output_base==OUT
    cert=read(OUT/"qualified.json")
    identity=checked_parent(parent)
    assert cert["identity"]==identity and cert["positions_sha256"]==digest(OUT/"positions.json")
    runtime=dict(parent,stage0=identity,qualification_sha256=digest(OUT/"qualified.json"))
    runtime["backend_id"]=content_sha(dict(protocol=identity,qualification=runtime["qualification_sha256"]))
    rows=[(q,LABELS[m],s) for q,m,s in jobs]
    old={v:k for k,v in LABELS.items()}
    def generate_row(q,label,seed,cap,unit):
        record=produce(q,old[label],seed,cap,unit)
        steps=len(record["output_ids"])-1
        record.update(prefill_write_policy="one native chunk-end INT8 base; one FP32 update per decode; requantize each 16 committed decodes",
                      recurrent_decode_steps=steps,decode_int8_writebacks_per_layer=steps//16,
                      window_tail_updates=steps%16)
        return record
    smoke=[(rows[0][0],label,1) for label in old]
    generate.generate_verified(kind,"smoke",smoke,runtime,generate_row,output_base=OUT)
    for row,label,seed in smoke:
        path=OUT/"endpoints/smoke"/row["id"]/str(seed)/label
        assert read(path/"validated.json")["sha256"]==digest(path/"result.json")
    generate.generate_verified(kind,"formal",rows,runtime,generate_row,output_base=OUT)
    for q,label,seed in rows:
        unit=OUT/"endpoints/formal"/q["id"]/str(seed)/label
        assert read(unit/"score.json")["result_sha256"]==read(unit/"validated.json")["sha256"]==digest(unit/"result.json")
    save_json(OUT/"finished.json",dict(assigned=len(rows),scored=len(rows),runtime=runtime["backend_id"]))
