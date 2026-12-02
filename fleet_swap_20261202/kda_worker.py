"""Run one transferred Canonical60 question on an admitted 4090 using the original KDA execution path."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
from prepare import B, K0, LEG, KPROTO, read, sha
from placement import OPS, NEW, EXP_SHA
from host55 import DEVICES, ROOT55, owners

GRAPH = B/"run/kda_rental_20261201/kda_cuda_graph"


def run(slot, q, seed):
    if slot in DEVICES:
        plan=read(ROOT55/"ops/placement.json")
        assert owners(plan)[q,seed]==slot
        root, graph, output=ROOT55/slot, ROOT55/"graph", ROOT55/"canonical60"
    else:
        plan=read(OPS/"assignment.json")["models"]["kda"]
        root, graph, output=(K0 if slot=="ling0" else LEG), GRAPH, NEW
        if (OPS/"host55/placement.json").exists():
            assert (q,seed) not in owners(read(OPS/"host55/placement.json"))
    assert Path.cwd()==root and [q,seed] in plan["pairs"][slot]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==plan["devices"][slot]
    sys.path[:0]=[str(root),str(graph)]
    import generate
    import graph_run
    import ling_bench
    from endpoint_protocol import FORMAL
    assert Path(generate.__file__).resolve()==root/"generate.py"
    assert Path(graph_run.__file__).resolve()==graph/"graph_run.py" and ling_bench.generate_verified is generate.generate_verified
    qualification=root/"run/kda_cuda_graph/qualification"
    rt=read(qualification/"runtime.json")
    if slot in DEVICES:
        from host55_graph_start import backend, verify_loaded
        meta=backend(graph_run.backend)
    else:
        meta=graph_run.backend()
    cert=read(qualification/"qualified.json")
    assert cert["backend_id"]==rt["backend_id"]==meta["backend_id"]
    assert rt["gpu"]==plan["devices"][slot]
    assert sha(root/"run/kda/endpoint_protocol.json")==cert["protocol_sha256"]==KPROTO
    for k in ("runtime","speed","replay"):
        assert sha(qualification/(k+".json"))==cert[k+"_sha256"]
    assert sha(root/"run/kda_fused/qualification/token_replay.json")==cert["parent_replay_sha256"]
    smoke=read(qualification/"smoke.json")
    assert set(smoke)==set(plan["methods"])==set(FORMAL["kda"])
    for m,r in smoke.items():
        assert sha(root/"run/kda_cuda_graph/endpoints/smoke/aime26_11/1"/m/"result.json")==r["result_sha256"]
    p=output/"run/kda/endpoint_protocol.json"
    assert sha(p)==plan["protocol"]==EXP_SHA
    protocol=read(p)
    assert sha(root/"run/kda/fit/masks_frozen.json")==protocol["frozen_masks"]
    rows=list(generate.define_jobs("kda",protocol,"formal",plan["methods"],[q],[seed]))
    assert [(r["ordinal"],s,m) for r,m,s in rows]==[(q,seed,m) for m in plan["methods"]]
    def attach(wrapper, tok, model, fit, runtime):
        assert runtime==rt
        assert all(tok.encode(r["prompt"],add_special_tokens=False)==r["ids"] for r,_,_ in rows)
        model.graph_wrapper=wrapper
        if slot in DEVICES:
            verify_loaded(wrapper, tok, model, fit, runtime, f"formal-q{q:02}-s{seed}")
    with patch.object(generate,"ROOT",output),graph_run.delayed_graph_startup():
        graph_run.ling("formal", rows,bank_type=graph_run.GraphBank,prepare=attach,metadata=meta,output_base=output/"run/kda")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

