"""Paired SGLang endpoints only. Historical HF pilot and mechanism records remain separate."""
import argparse
from collections import Counter
from endpoint_protocol import FORMAL, FIRST_SEEDS
from study import ROOT,digest,read,save_json
from summarize import endpoints


def main(complete):
    base=ROOT/"run/gdn_sglang"
    original=ROOT/"run/gdn"
    out=base/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    spec=read(original/"endpoint_protocol.json")
    assert digest(base/"endpoint_protocol.json")==digest(original/"endpoint_protocol.json")
    qualified=read(base/"qualification/qualified.json")
    baseline=read(base/"qualification/sglang_speed.json")["runtime"]
    assert digest(base/"qualification/sglang_speed.json")==qualified["benchmark_sha256"]
    assert baseline["backend_id"]==qualified["backend_id"]
    admitted={baseline["backend_id"]:baseline}
    graph=ROOT/"run/gdn_cuda_graph"
    proofs=graph/"qualification"
    if (proofs/"smoke.json").exists():
        cert=read(proofs/"qualified.json")
        assert cert["parent_backend_id"]==baseline["backend_id"] and cert["gpu"]==baseline["gpu"]
        assert cert["protocol_sha256"]==digest(base/"endpoint_protocol.json")
        for name in ("runtime","replay","speed"):
            assert digest(proofs/(name+".json"))==cert[name+"_sha256"]
        run=read(proofs/"runtime.json")
        assert run["backend_id"]==cert["backend_id"] and run["masks_sha256"]==baseline["masks_sha256"]
        smoke=read(proofs/"smoke.json")
        assert set(smoke)==set(FORMAL["gdn"])==set(cert["methods"])
        for label,row in smoke.items():
            unit=graph/"endpoints/smoke/aime26_01/1"/label
            assert row["sha256"]==read(unit/"validated.json")["sha256"]==digest(unit/"result.json")
        admitted[run["backend_id"]]=run
    files,backends={},{}
    for q in spec["cases"]:
        for seed in FIRST_SEEDS["gdn"]:
            for label in FORMAL["gdn"]:
                dr=base/"endpoints/formal"/q/str(seed)/label
                if not (dr/"score.json").exists():continue
                sha=digest(dr/"result.json")
                assert read(dr/"score.json")["result_sha256"]==read(dr/"validated.json")["sha256"]==sha
                result=read(dr/"result.json")
                identity=result["runtime"]["backend_id"]
                assert result["runtime"]==admitted[identity]
                key=str(dr.relative_to(base))
                files[key]=sha
                backends[key]=identity
    expected=len(spec["cases"])*len(FIRST_SEEDS["gdn"])*len(FORMAL["gdn"])
    if complete:
        assert len(files)==expected
        assert len(list((base/"question_replay").glob("*/*/*.json")))==expected
    endpoints(base,out)
    counts=Counter(backends.values())
    save_json(out/"endpoint_receipt.json",dict(model="gdn",backend="SGLang",backend_id=next(iter(counts)) if len(counts)==1 else None,
              counts_by_backend=dict(counts),backend_by_unit=backends,
              target=expected,completed_and_scored=len(files),paired_readouts_complete=complete,raw_sha256=files,
              protocol_sha256=digest(original/"endpoint_protocol.json"),mask_sha256=spec["frozen_masks"]))
    if complete:
        from report_zh import main as render_report
        render_report()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--complete",action="store_true")
    main(p.parse_args().complete)
