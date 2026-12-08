"""Validate the two closed 256K baselines on their original GPU slots."""

from array import array
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(os.environ.get("LING_CAMPAIGN_ROOT", "/srv/recurrent-assets/ling-kda-20261204"))
PROTOCOL = "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f"
SCORER = "fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD = "0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
FP_RELEASE = "26049c8a47ed15e3e33d9daf7518646f73debf70abae4b7616b51dae616dc922"
LQ_RELEASE = "c15790a411e861b4b0e397ee3407e97d1c4b6007ee4c3cb6d3f1f97859951df1"
FP = BASE / "fp-state-256k-canonical60-20261204"
LQ = BASE / "leapquant-w16-256k-20261204"
NATIVE = LQ / "native_256k_protocol.json"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream,"sha256").hexdigest()


def hashes(values):
    assert sys.byteorder == "little"
    return sha256(array("q",values).tobytes()).hexdigest()


def verified_protocol():
    assert digest(NATIVE) == PROTOCOL
    protocol = load(NATIVE)
    fp = load(FP/"fp_protocol.json")
    assert fp["paired_protocol_sha256"] == PROTOCOL
    assert (fp["cases"],fp["sampler"]) == (protocol["cases"],protocol["sampler"])
    assert protocol["context_length"] == fp["context_length"] == 262144
    assert protocol["reserve_tokens"] == fp["reserve_tokens"] == 512
    assert len(protocol["cases"]) == 30
    for q,v in protocol["cases"].items():
        assert v["id"] == q and v["prompt_sha"] == hashes(v["ids"])
        assert len(v["ids"])+v["cap"]+512 == 262144
    return protocol


def verify(slot):
    protocol = verified_protocol()
    plan = load(LQ/"plan.json")
    owned = plan["slots"][slot]
    gpu = plan["gpu_uuids"][slot] if "gpu_uuids" in plan else load(FP/"fp_protocol.json")["gpu_uuids"][slot]
    actual = subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert actual == gpu and len(owned) == len(set(map(tuple,owned))) == 20
    assert len({q for q,s in owned}) == 10 and Counter(s for q,s in owned) == {1:10,2:10}
    by_method = {}
    for mode,root,src,method in (
        ("fp",FP,FP_RELEASE,"Ling_FP_STATE_256K_matched"),("leap",LQ,LQ_RELEASE,"Ling_LeapQuant_W16_R4")
    ):
        home = root/"slots"/slot
        done = load(home/"complete.json")
        expected_protocol = PROTOCOL if mode == "leap" else digest(FP/"fp_protocol.json")
        assert done["gpu"] == gpu and done["scored"] == 20 and done["arm"] == method
        if mode == "fp":
            assert done["protocol_sha256"] == expected_protocol
        else:
            assert plan["paired_protocol_sha256"] == expected_protocol and plan["rank"] == 4
        assert set(done["records"]) == {f"{q}/{s}" for q,s in owned}
        attempt = Path((home/"current").read_text().strip())
        assert (attempt/"exit.code").read_text().strip() == "0"
        assert digest(root/"releases"/src/"SHA256SUMS") == src
        rows = []
        for q,s in owned:
            unit = home/"endpoints"/q/str(s)
            rp,sp = unit/"result.json",unit/"score.json"
            r,score = load(rp),load(sp)
            sha,ssha = digest(rp),digest(sp)
            assert ssha == done["records"][f"{q}/{s}"] and score["result_sha256"] == sha
            assert (r["question"],r["seed"],r["method"],r["gpu"]) == (q,s,method,gpu)
            assert (score["question"],score["seed"],score["method"]) == (q,s,method)
            assert r["protocol_sha256"] == expected_protocol and r["source_sha256"] == src
            assert r["prompt_sha256_int64le"] == protocol["cases"][q]["prompt_sha"]
            assert r["cap"] == protocol["cases"][q]["cap"]
            assert r.get("graph_replays") == len(r["output_ids"])-1
            assert r["token_sha256_int64le"] == hashes(r["output_ids"])
            assert score["gold_sha256"] == GOLD and score["scorer_sha256"] == SCORER
            assert type(score["correct"]) is bool and score["tokens"] == len(r["output_ids"])
            assert score["end"] == r["end"]
            rows.append(dict(config=mode,question=q,seed=s,correct=score["correct"],termination=r["end"],
                tokens=score["tokens"],cap=r["cap"],prompt_sha256=r["prompt_sha256_int64le"],
                output_sha256=r["token_sha256_int64le"],result_sha256=sha,score_sha256=ssha,origin="reused"))
        by_method[mode] = rows
    fit = BASE/"source/gpu2/run/kda/fit"
    metadata = load(fit/"masks_frozen.json")
    fits = {f"layer_{int(layer):02}.pt":value for layer,value in metadata["layers"].items()}
    assert len(fits) == 18 and all(digest(fit/name)==value for name,value in fits.items())
    return dict(slot=slot,gpu=gpu,owned=owned,configs=by_method,plan_sha256=digest(LQ/"plan.json"),
        protocol_sha256=PROTOCOL,fit_sha256=digest(fit/"masks_frozen.json"),fit_layers=fits,
        fp_release=FP_RELEASE,leap_release=LQ_RELEASE)


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1])))
