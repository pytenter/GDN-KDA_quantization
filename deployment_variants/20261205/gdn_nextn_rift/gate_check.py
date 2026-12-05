"""Read actual GPU evidence, including the short-to-long transition during generation."""
from pathlib import Path
import sys
import numpy as np
import hashlib
from panel import GDN,SLOT,STAGE,read,save,sha

def rel(a,b):
    x=a.astype(np.float64); y=b.astype(np.float64)
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))

def logits(p):
    rows={}
    for f in p.glob("logits-*.npy"):
        offset=int(f.stem.split("-")[1])
        for j,v in enumerate(np.load(f,allow_pickle=False)):
            assert j+offset not in rows
            rows[j+offset]=v
    return rows

def main():
    base,full,trial,dest=map(Path,sys.argv[1:])
    arm=read(trial/"manifest.json")["arm"]
    a=read(base/"gate-short.json"); b=read(trial/"gate-short.json")
    assert a["output_ids"]==b["output_ids"] and len(b["output_ids"])>=32
    x,y=logits(base),logits(trial)
    errors=[rel(x[i],y[i]) for i in range(len(b["output_ids"]))]
    assert max(errors)<=.005 and all(x[i].argmax()==y[i].argmax() for i in range(len(errors))),max(errors)
    branch=read(trial/"prefix-branches.json")
    assert branch["next_outputs_and_all_packed_fields_exact"] and branch["accepted_input_lengths"]==[1,2,3,4]
    with np.load(full/"draft-short-logits.npz") as f,np.load(trial/"draft-short-logits.npz") as t:
        assert set(f.files)==set(t.files)>={"decode1","decode2"}
        draft_errors={k:rel(f[k],t[k]) for k in f.files}
        assert max(draft_errors.values())<=.005,draft_errors
    cross=read(trial/"gate-cross.json")
    assert cross["prompt_count"]<4096 and cross["prompt_count"]+cross["generated"]>=4368
    memo={}
    for name in ("decode1","decode2","extend"):
        files=list(trial.glob(f"reads-long-{name}*-budget.json"))
        assert files,(name,"no observed attention reading past cutoff")
        for f in files:
            v=read(f); h=v["history"]
            assert v["physical_ids_verified"] and h>4096
            assert v["visible_history"]==(h if arm=="B" else 4096)
            if GDN and arm=="D":
                assert [(x["kv_head"],x["verified_keys"],x["verified_values"]) for x in v["per_head_reads"]]==[
                    (head,4096,4096) for head in range(4)]
        memo[name]=len(files)
    refresh=[]
    if arm=="D":
        rs=sorted((trial/"selection-long").glob("refresh-*.json"))
        assert len(rs)>=2
        limit=4 if GDN else 1; last=None
        for f in rs:
            t=read(f); n=t["history"]
            assert (t["observers"],t["block_size"],t["kv_heads"])==(64,128,limit)
            assert t["scan_keys"]==n
            assert t["last_query"]-t["first_query"]==63
            assert len(t["selected_early_by_kv_head"])==limit
            for v in t["selected_early_by_kv_head"]:
                assert len(v)==2048 and sorted(set(v))==v and 0<=v[0]<=v[-1]<n-2048
            if last: assert last["next_due"]<=n<=last["next_due"]+3
            else: assert 4097<=n<=4100
            refresh.append(dict(history=n,heads=limit,index_sha256=sha(f)))
            last=t
        assert any(any(max(ids)>=2048 for ids in read(f)["selected_early_by_kv_head"]) for f in rs)
    strict=read(trial/"strict-sampling.json")
    assert strict["actual_seed"]==1 and strict["strict_threshold_single"]==strict["strict_threshold_accum"]==1
    historic=None
    if GDN:
        historic=read(STAGE/SLOT/"positions.json")["positions"]["0A"][0]["logits"]
        historic=dict(stage0_sha256=historic,deterministic_engine_sha256=hashlib.sha256(x[0].tobytes()).hexdigest())
        historic["identical"]=historic["stage0_sha256"]==historic["deterministic_engine_sha256"]
    save(dest,dict(arm=arm,ordinary_target_max_relative_logits=max(errors),short_draft_relative_logits=draft_errors,
          target_positions=len(errors),cross=cross["generated"],short_prompt=cross["prompt_count"],reads=memo,
          refreshes=refresh,branches=branch,strict_sampling=strict,historical_0A_prefill=historic,
          physical_sha256=sha(trial/"physical.json")),True)

if __name__=="__main__": main()
