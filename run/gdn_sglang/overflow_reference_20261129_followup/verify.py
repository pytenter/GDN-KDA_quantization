"""Read-only verification of the two captures and both CPU recomputations."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda:stream.read(4<<20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    exits = read(HERE/"worker_exits.json")
    assert set(exits) == {"selected","random"} and all(x["returncode"] == 0 for x in exits.values())
    report = {"worker_exits":exits,"methods":{}}
    for case in exits:
        folder = HERE/case
        cap = read(folder/"capture.json")
        point = read(folder/"first_bad_write.json")
        ref = read(folder/"reference.json")
        assert ref["implementation_sha256"] == sha(HERE/"reference.py")
        for name,val in ref["input_sha256"].items():
            assert sha(folder/name)==val, name
        start = read(folder/"start.json")
        failure = read(BASE/"continuation_20261129/failures"/("aime26_10_s1_"+cap["method"]+".json"))
        trial = BASE/"endpoints/formal"/failure["unit"]
        assert sha(trial/"start.json")==failure["start_sha256"]==start["formal_start_sha256"]
        assert not any((trial/name).exists() for name in ("score.json","validated.json","result.json"))
        assert cap["protocol_sha256"]==failure["protocol"]==sha(BASE/"endpoint_protocol.json")
        assert cap["backend_id"]==failure["backend"]==read(BASE/"qualification/qualified.json")["backend_id"]
        assert cap["first_bad_write"]==point
        window = read(folder/"near_failure_window.json")
        first = next((x for x in window if not x["inputs_finite"] or not x["old_high_finite"]
                      or not x["old_scale_finite"] or x["new_high_nonfinite"] or x["new_scale_nonfinite"]
                      or x["output_nonfinite"]),None)
        item = dict(formal_failure_tokens=failure["tokens"],replayed_failure_tokens=cap["nonfinite_logits_at"],
                    matched_original_failure_count=cap["nonfinite_logits_at"]==failure["tokens"],
                    first_anomaly_in_window=first,window_length=len(window),window_sha256=sha(folder/"near_failure_window.json"),
                    reference_sha256=sha(folder/"reference.json"),gpu=cap["gpu"],
                    hashes=ref["input_sha256"],formal_unit_kept_unscored=True)
        if case=="selected":
            prior=BASE/"incidents/20261129_q10_s1_H_row_c_16/diagnostic"
            assert sha(prior/"generated_ids.int64le")==cap["token_sha256"]==read(prior/"outcome.json")["token_sha256_int64le"]
            point1=HERE.with_name("overflow_reference_20261129")/"selected/fault_step.npz"
            with np.load(point1,allow_pickle=False) as a, np.load(folder/"fault_step.npz",allow_pickle=False) as b:
                assert set(a)==set(b)
                diff=[k for k in a if a[k].dtype!=b[k].dtype or a[k].shape!=b[k].shape or a[k].tobytes()!=b[k].tobytes()]
            item.update(fixed_token_stream_sha256=cap["token_sha256"],fields_differing_across_two_live_captures=diff)
        else:
            assert sha(folder/"generated_ids.int64le")==cap["token_sha256"]
            item.update(replay_token_sha256=cap["token_sha256"],historical_full_token_stream_available=cap["full_original_token_stream_available"])
        report["methods"][case]=item
    target=HERE/"verification.json"
    if target.exists():
        assert read(target)==report
    else:
        with target.open("x") as stream:
            json.dump(report,stream,indent=2,allow_nan=False)
            stream.write("\n")
    print("Verified captured files, CPU results, formal boundaries, and worker exits.")


if __name__=="__main__":
    main()
