"""Admit the timed sequence only after real attention reads and accepted commits qualify."""
import json
from array import array
from hashlib import sha256
from pathlib import Path
import sys

root=Path(sys.argv[1]).resolve()
cases=json.loads((root/"jobs/qual.json").read_bytes())
def load(path):
    return json.loads(path.read_bytes())

all_configs={}
initial={}
common=None
comparison=[]
for budget in (1024,):
    for arm in "CDF":
        attempt=Path((root/"attempts"/f"qual-{arm}-{budget}.current").read_text().strip())
        assert (attempt/"exit.code").read_text().strip()=="0",(arm,budget)
        assert load(attempt/"prefix-branches.json")["next_outputs_and_all_packed_fields_exact"]
        assert load(attempt/"complete.json")["requests"]==cases
        config=load(attempt/"manifest.json")
        same={k:config[k] for k in ("target_codec_sha256","target_hook_sha256","model_index_sha256",
                                    "draft_sha256","source_sha256","gpu_uuid","argv","sampling","code_sha256")}
        if common is None:
            common=same
        assert same==common
        item=dict(name=config["config"],budget=budget,units=[])
        for case in cases:
            dest=attempt/case
            result=load(dest/"result.json")
            reads={f.stem.removeprefix("read-"):load(f) for f in dest.glob("read-*.json")}
            assert {"ruler-prefill-last","decode1","decode2","extend"}<=set(reads)
            kept=budget if arm=="C" else budget//2
            for label,read in reads.items():
                history=read["history"]
                pos=read["positions"]
                assert read["physical_addresses_verified"] and read["positions_are_absolute"]
                assert read["kv_heads"]==1 and history>budget and len(pos)==len(set(pos))==budget
                assert pos==sorted(pos) and all(0<=p<history for p in pos)
                assert pos[-kept:]==list(range(history-kept,history))
                assert all(p<history-kept for p in pos[:-kept])
            refresh=load(dest/"refresh.json")
            evidence=refresh["ranking_sources"]
            old_block_counts=[]
            if arm=="C":
                assert refresh["initial"]==refresh["decode"]==0 and not evidence
            else:
                assert refresh["initial"]==1
                selected=list(sorted(dest.glob("refresh-*.json")))
                assert len(selected)==refresh["initial"]+refresh["decode"]
                for path in selected:
                    view=load(path)
                    chosen,=view["selected_early_by_kv_head"]
                    assert len(chosen)==len(set(chosen))==512
                    blocks=sorted({position//128 for position in chosen})
                    assert len(blocks)==4
                    assert chosen==[p for block in blocks for p in range(128*block,128*(block+1))]
                    assert chosen[-1]<view["history"]-512
                    old_block_counts.append(len(blocks))
                assert evidence[0]["source"]=="draft_prefill_queries" and evidence[0]["queries"]==64
                key=(budget,case)
                prefill=reads["ruler-prefill-last"]
                first=prefill["positions"]
                initial_route=dict(source=evidence[0],input_sha256=result["input_sha256_uint32le"],
                    history=prefill["history"],query_count=prefill["query_count"],kv_heads=prefill["kv_heads"])
                if key in initial:
                    previous,prior_route=initial[key]
                    assert initial_route==prior_route
                    assert first==previous, (budget,case,"initial logical positions differ")
                    comparison.append(dict(id=case,budget=budget,same_initial_algorithm=True,
                        initial_read_overlap=len(set(first)&set(previous)),identical_indices=first==previous,
                        remote_overlap=len(set(first[:-kept])&set(previous[:-kept])),
                        original_initial_position_sha256=sha256(array("I",previous).tobytes()).hexdigest(),
                        target_guided_initial_position_sha256=sha256(array("I",first).tobytes()).hexdigest()))
                initial[key]=(first,initial_route)
                expected="committed_draft_queries" if arm=="D" else "last_accepted_target_query"
                assert len(evidence)==1+refresh["decode"]
                assert all(e["source"]==expected and e["queries"]==(64 if arm=="D" else 1) for e in evidence[1:])
                for prev,event in zip(refresh["events"],refresh["events"][1:]):
                    assert 124<=event["history"]-prev["history"]<=132
                if refresh["decode"]:
                    assert any(label.endswith("-after-refresh") for label in reads)
            target=refresh.get("target_refresh",[])
            assert len(target)==(refresh["decode"] if arm=="F" else 0)
            for event in target:
                assert event["target_layer"]==23 and event["target_query_position"]==event["history"]-1
                assert 0<=event["verify_row"]<4 and event["target_map_is_distinct_cache"]
                assert event["returned_indices_are_logical"]
            round_rows=[json.loads(line) for line in (dest/"verification-rounds.jsonl").read_text().splitlines()]
            assert round_rows and all(0<=r["accepted_draft_tokens"]<=3 for r in round_rows)
            item["units"].append(dict(id=case,reads={p:{k:v for k,v in r.items() if k!="positions"}
                                            for p,r in reads.items()},accepted_rounds=len(round_rows),
                       output_tokens=result["completion_tokens"],finish=result["finish"],
                       initial=refresh["initial"],decode_refreshes=refresh["decode"],
                       selected_complete_old_blocks=old_block_counts,
                       ranking_sources=evidence,target_refresh=target))
        if arm in "DF":
            assert any(u["decode_refreshes"]>0 for u in item["units"]),item["name"]
        all_configs[config["config"]]=item

assert len(all_configs)==3 and len(comparison)==2
(root/"qualification.json").write_text(json.dumps(dict(configs=all_configs,initial_comparisons=comparison),
                                                   ensure_ascii=False,indent=2)+"\n")
print("PASS all three real attention-index, routing and accepted-prefix gates",flush=True)
