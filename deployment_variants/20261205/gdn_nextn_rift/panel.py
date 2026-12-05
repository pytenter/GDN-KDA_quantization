"""Shared canonical panel, durable records, physical GPU assignments and prior-result verification."""
from array import array
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

CODE=Path(__file__).resolve().parent
MODEL=os.environ["DYN_MODEL"]
SLOT=os.environ["DYN_SLOT"]
GDN=MODEL=="gdn"
STUDY=Path("/srv/recurrent-rental/gdn-three-20261202" if GDN else "/srv/recurrent-aux/kda-176k-20261202")
ROOT=STUDY/("gdn-rift-dyn-aime30x2-20261203" if GDN else "ling-rift-dyn-aime30x2-20261203")
CANON=STUDY/("deployed/slot0" if GDN else "canonical60")
STAGE=STUDY/"stage0-w16-20261203"
RELEASE=STAGE/"software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
EARLIER=STUDY/"ling-rift-mtp-20261203"
OLD_PANEL=STUDY/"ling-rift-aime30x2-20261203"
PROTOCOL=CANON/f"run/{MODEL}/endpoint_protocol.json"
RUNTIME=(CANON if GDN else STUDY/"gpu2")/f"run/{MODEL}_cuda_graph/qualification/runtime.json"
PROTO_SHA=("5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152" if GDN
           else "b3bfe3d96c7865d8e61e7aff4fef2ada2148bdac132b05a4c9d5490c5520d4f0")
SCORER="fa5dd904c7d1887df4b8c23613f37b8d438ea494cb72607b89be8e07d55a343b"
GOLD="0a744825990f027c6c4455b78776512964bfdbde1e39e8826ad188c6a0d74b9d"
DEVICES={"a":os.environ.get("GDN_KDA_GPU_RENTAL_A", "<RENTAL_A>"),"b":os.environ.get("GDN_KDA_GPU_RENTAL_B", "<RENTAL_B>"),
         "c":os.environ.get("GDN_KDA_GPU_RENTAL_C", "<RENTAL_C>"),"0":os.environ.get("GDN_KDA_GPU_KDA_0", "<KDA_0>"),
         "1":os.environ.get("GDN_KDA_GPU_KDA_1", "<KDA_1>")}
ARMS={"a":"D","b":"B","c":"C"}
GPU=DEVICES[SLOT]
STOPS=[248044,248046] if GDN else [156895]
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
def tokens_sha(ids):
    a=array("q",ids)
    if sys.byteorder!="little": a.byteswap()
    return hashlib.sha256(a.tobytes()).hexdigest()
def save(p,obj,frozen=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=p.parent,delete=False) as fp:
        tmp=Path(fp.name)
        try:
            json.dump(obj,fp,ensure_ascii=False,sort_keys=True,allow_nan=False)
            fp.write("\n"); fp.flush(); os.fsync(fp.fileno())
            if frozen:
                try: os.link(tmp,p)
                except FileExistsError:
                    if tmp.read_bytes()!=p.read_bytes(): raise ValueError(f"Conflicting record {p}")
            else: os.replace(tmp,p)
        finally: tmp.unlink(missing_ok=True)

def unit(q,s,arm,root=ROOT):
    return root/"endpoints/formal"/f"aime26_{q:02}"/str(s)/arm

def verified(q,s,arm,root=ROOT,close=False):
    path=unit(q,s,arm,root)
    res,seal,score=[path/n for n in ("result.json","validated.json","score.json")]
    if not res.is_file():
        assert not seal.exists() and not score.exists()
        return None
    if not seal.exists() and not close: return None
    digest=sha(res)
    if not seal.is_file():
        r=read(res); case=read(PROTOCOL)["cases"][f"aime26_{q:02}"]; ids=r["output_ids"]
        assert (r["scope"],r["question"],r["model"],r["method"],r["seed"])==("formal",case["id"],MODEL,arm,s)
        assert r["protocol_sha256"]==PROTO_SHA and r["study_release"]==sha(ROOT/"release.json")
        assert r["cap"]==case["cap"] and r["prompt_sha256_int64le"]==case["prompt_sha"]==tokens_sha(case["ids"])
        assert r["token_sha256_int64le"]==tokens_sha(ids) and 0<len(ids)<=r["cap"]
        assert sorted(r["stop_ids"])==STOPS and not any(t in STOPS for t in ids[:-1])
        assert (ids[-1] in STOPS and r["end"]=="eos") or (r["end"]=="length" and len(ids)==r["cap"] and ids[-1] not in STOPS)
        if arm=="D" and r["prompt_count"]+len(ids)>4096+8:
            assert (path/"refresh-0001.json").is_file(), f"Missing first refresh for {path}"
            if r["prompt_count"]+len(ids)>4096+128+8: assert (path/"refresh-0002.json").is_file()
        save(seal,dict(sha256=digest,protocol_sha256=PROTO_SHA,model=MODEL,method=arm,sample=case["id"],
                       scope="formal",seed=s,token_count=len(ids),finish=r["end"]),True)
    cert=read(seal)
    assert cert["sha256"]==digest and cert["protocol_sha256"]==PROTO_SHA
    if not score.is_file() and close:
        subprocess.run(["bash",str(CANON/"run.sh"),MODEL,"score","--record",str(seal)],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
    if not score.is_file(): return None
    v=read(score)
    assert (v["model"],v["method"],v["question_id"],v["seed"])==(MODEL,arm,f"aime26_{q:02}",s)
    assert v["scope"]=="formal" and v["scorer_sha256"]==SCORER and v["gold_sha256"]==GOLD
    assert v["result_sha256"]==digest and v["tokens"]==cert["token_count"] and type(v["correct"])==bool
    return v

def finished(q,s,arm):
    if not GDN and arm in ("B","C"):
        old=verified(q,s,arm,OLD_PANEL)
        if old:
            save(unit(q,s,arm)/"reused.json",dict(source=str(unit(q,s,arm,OLD_PANEL)),
                 score_sha256=sha(unit(q,s,arm,OLD_PANEL)/"score.json"),result_sha256=old["result_sha256"]),True)
            return old
    return verified(q,s,arm,close=True)
