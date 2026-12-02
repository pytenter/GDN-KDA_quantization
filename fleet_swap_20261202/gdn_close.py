"""Preserve the original paired readouts and endpoint summaries after the GDN GPU move."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
from prepare import B,R,GPROTO,read,sha,write
from gdn_return import BASE,L,REMOTE,SLOTS,Z,link,rsync


def wait(p):
    while not p.is_file():
        time.sleep(20)
    return read(p)


def worker(slot):
    root=R/slot
    assert Path.cwd()==root
    sys.path.insert(0,str(root))
    import gdn_sglang as original
    paired=original.question_readouts
    subset=R/"readouts"/slot
    assert sha(subset/"endpoint_protocol.json")==GPROTO
    def routed(base,*args):
        assert base==root/"run/gdn_sglang"
        return paired(subset,*args)
    with patch.object(original,"question_readouts",routed):
        original.main("readouts")


def rental(slot):
    root=R/slot
    wait(R/"devices"/slot/"finished.json")
    src=Z/"transport/control/fleet-swap/readout-inputs"/slot
    index=wait(src/"selection.json")
    assert index["assignment_sha256"]==sha(R/"fleet-assignment.json")
    subset=R/"readouts"/slot
    for name,digest in index["files"].items():
        assert sha(src/name)==digest
        link(src/name,subset/name)
    assert sha(subset/"endpoint_protocol.json")==GPROTO
    wrapper=root/"gdn_sglang.sh"
    env,_,_=wrapper.read_text().partition('if [[ "$1" == hf-bench ]]')
    env+='export PYTHONPATH="$PYTHONPATH:$PWD"\nexec "$py" -u -B "$@"'
    cache=Z/"cache"/slot
    with (Z/slot/"slot.lock").open("a+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        cmd=["bash","-c",env,str(wrapper),str(Path(__file__).resolve()),"worker",slot]
        subprocess.run(cmd,cwd=root,check=True,pass_fds=(lease.fileno(),),env=dict(os.environ,
             TRITON_CACHE_DIR=str(cache/"triton"),CUDA_CACHE_PATH=str(cache/"cuda"),XDG_CACHE_HOME=str(cache),HF_HOME=str(cache/"hf")))
    out=Z/"transport/out/fleet-swap/readouts"/slot
    results={}
    for path in (subset/"question_replay").glob("*/*/*.json"):
        rel=path.relative_to(subset/"question_replay")
        link(path,out/"rows"/rel)
        results[str(rel)]=sha(path)
    assert set(results)==set(index["rows"])
    write(out/"complete.json",dict(runtime=read(root/"run/gdn_sglang/qualification/qualified.json")["backend_id"],
              device=read(root/"deployment.json")["uuid"],selection_sha256=sha(src/"selection.json"),files=results))


def central():
    wait(L/"gdn-return-complete.json")
    cfg=read(L/"assignment.json")["models"]["gdn"]
    protocol=read(BASE/"endpoint_protocol.json")
    failed={}
    for p in (BASE/"continuation_20261129/failures").glob("*.json"):
        r=read(p)
        u=BASE/"endpoints/formal"/r["unit"]
        assert sha(u/"start.json")==r["start_sha256"] and sha(B/r["log"])==r["log_sha256"]
        assert not (u/"validated.json").exists() and not (u/"score.json").exists()
        failed[r["unit"]]=r["log_sha256"]
    scored={}
    backends={}
    old=read(BASE/"qualification/sglang_speed.json")["runtime"]
    graph=read(B/"run/gdn_cuda_graph/qualification/runtime.json")
    known={rt["backend_id"]:rt for rt in [old,graph]+[read(L/"incoming-gdn"/slot/"graph/runtime.json") for slot in SLOTS]}
    output=L/"readout-inputs"
    for slot in SLOTS:
        folder=output/slot
        selected=[]
        for q,_ in cfg["pairs"][slot]:
            short=f"aime26_{q:02}"
            for seed in protocol["historical_seeds"]:
                rel=Path(short)/str(seed)
                source=BASE/"endpoints/formal"/rel
                dest=folder/"endpoints/formal"/rel
                fp=source/"FP/result.json"
                fp_valid=(source/"FP/validated.json").is_file()
                if fp_valid:link(fp,dest/"FP/result.json")
                for m in cfg["methods"]:
                    key=str(rel/m)
                    if key in failed:continue
                    case=source/m
                    h=sha(case/"result.json")
                    assert read(case/"validated.json")["sha256"]==read(case/"score.json")["result_sha256"]==h
                    rt=read(case/"result.json")["runtime"]
                    assert rt==known[rt["backend_id"]]
                    scored[key]=h
                    backends[key]=rt["backend_id"]
                    if fp_valid:
                        link(case/"validated.json",dest/m/"validated.json")
                        selected.append(str(rel/(m+".json")))
        link(BASE/"endpoint_protocol.json",folder/"endpoint_protocol.json")
        sources={str(p.relative_to(folder)):sha(p) for p in folder.rglob("*") if p.is_file() and p.name!="selection.json"}
        write(folder/"selection.json",dict(files=sources,rows=sorted(selected),assignment_sha256=sha(L/"assignment.json")))
    assert len(scored)+len(failed)==480
    while not rsync(str(output)+"/",REMOTE+"control/fleet-swap/readout-inputs/"):
        time.sleep(25)
    ret=L/"incoming-readouts"
    ret.mkdir(exist_ok=True)
    while True:
        if rsync(REMOTE+"out/fleet-swap/readouts/",str(ret)+"/") and all((ret/s/"complete.json").is_file() for s in SLOTS):break
        time.sleep(30)
    for slot in SLOTS:
        outcome=read(ret/slot/"complete.json")
        expected=read(output/slot/"selection.json")
        assert outcome["device"]==cfg["devices"][slot] and outcome["selection_sha256"]==sha(output/slot/"selection.json")
        assert set(outcome["files"])==set(expected["rows"])
        for name,d in outcome["files"].items():
            row=ret/slot/"rows"/name
            data=read(row)
            assert sha(row)==d and data["fp_endpoint_sha256"]==scored[str(Path(name).parent/"FP")]
            assert data["frozen_mask_sha256"]==protocol["frozen_masks"] and data["arm"]==Path(name).stem
            dst=BASE/"question_replay"/name
            if dst.exists():
                assert read(dst)["fp_endpoint_sha256"]==data["fp_endpoint_sha256"]
            else:link(row,dst)
    sys.path.insert(0,str(B))
    from summarize import endpoints
    out=BASE/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    endpoints(BASE,out)
    result=dict(model="gdn",backend="SGLang",backend_id=None,target=480,terminal=len(scored)+len(failed),
       completed_and_scored=len(scored),retained_nonfinite=len(failed),unscored_failures=failed,
       counts_by_backend=dict(Counter(backends.values())),backend_by_unit=backends,raw_sha256=scored,
       paired_readouts_complete_for_scored_with_fp=True,paired_readout_source_gpu={s:cfg["devices"][s] for s in SLOTS},
       protocol_sha256=GPROTO,mask_sha256=protocol["frozen_masks"],placement_sha256=sha(L/"assignment.json"))
    write(L/"gdn-complete.json",result)
    from gdn_return import atomic
    atomic(out/"endpoint_receipt.json",result)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="worker":worker(sys.argv[2])
    else:
        loc=(L if action=="central" else R)
        key=action if action=="central" else action+"-"+sys.argv[2]
        with (loc/("readouts-"+key+".lock")).open("a+") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if action=="central":central()
            else:rental(sys.argv[2])

