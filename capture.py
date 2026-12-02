"""Acquire real teacher-forced drives and FP references once per document."""
import argparse
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path
import torch

from study import ANCHORS, HORIZON, FUTURE, ROOT, digest, panel, read, save_json
from models import Boundary, Model


class Recorder:
    def __init__(self):
        self.end = 0
        self.states,self.records = {},defaultdict(lambda:defaultdict(list))
        self.position_weights = {}
    def state(self,i,state):
        if self.end in ANCHORS: self.states[i,self.end]=state.detach().cpu().clone()
    def drive(self,i,q,k,v,decay,beta):
        if self.end<=ANCHORS[0]: return
        buf=self.records[i]
        for name,t in (("q",q),("k",k),("v",v),("a",decay),("beta",beta)):
            buf[name].append(t[0,-1].detach().clone())
    def norm(self,i,head,z,*args):
        if self.end<=ANCHORS[0] or self.end>ANCHORS[-1]+FUTURE: return
        for k,t in (("core",head),("z",z)):
            self.records[i][k].append(t.reshape(-1,128).detach().clone())
    def out(self,i,buf):
        if ANCHORS[0]<self.end<=ANCHORS[-1]+FUTURE:
            self.records[i]["out"].append(buf[0,-1].detach().clone().float())
    def materialize(self):
        return {i:dict(states={a:self.states[i,a] for a in ANCHORS},
                       **{k:torch.stack(seq).cpu() for k,seq in buf.items()})
                for i,buf in self.records.items()}


def torch_file(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+".partial."+str(os.getpid()))
    try:
        torch.save(obj,tmp)
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)


@torch.inference_mode()
def main(kind):
    model=Model(kind)
    base=ROOT/"run"/kind/"reference"; base.mkdir(parents=True,exist_ok=True)
    docs=panel()
    print("loaded",kind,model.identity,flush=True)
    save_json(base/"model.json",model.identity)
    geometry=base/"geometry.pt"
    if not geometry.exists():torch_file(geometry,model.geometry())
    for d in docs:
        dest=base/(d["id"]+".pt")
        receipt=dest.with_suffix(".json")
        if receipt.exists():
            r=read(receipt)
            assert r["sha256"]==digest(dest) and r["document_sha256"]==d["sha"]
            continue
        ids=model.tokenizer(d["text"],add_special_tokens=False).input_ids[:ANCHORS[-1]+HORIZON]
        assert len(ids)==ANCHORS[-1]+HORIZON
        rec=Recorder()
        tic=time.monotonic()
        with Boundary(model,storage="fp32",recorder=rec) as b:
            cache=b.new_cache()
            rec.end=ANCHORS[0]
            logits,cache=model.forward(ids[:rec.end],cache,0)
            for start in range(rec.end,len(ids)):
                rec.end=start+1
                logits,cache=model.forward([ids[start]],cache,start)
            b.check(cache,1+len(ids)-ANCHORS[0])
            records=rec.materialize()
            assert all(v["a"].shape[0]==len(ids)-ANCHORS[0] and v["out"].shape[0]==ANCHORS[-1]+FUTURE-ANCHORS[0] for v in records.values())
            assert all(torch.isfinite(t).all() for v in records.values() for t in v.values() if torch.is_tensor(t))
            torch_file(dest,dict(id=d["id"],role=d["role"],document_sha256=d["sha"],ids=ids,layers=records))
            i=next(iter(model.layers))
            meta=dict(role=d["role"],document=d["id"],document_sha256=d["sha"],sha256=digest(dest),
                      input_ids_sha256=hashlib.sha256(bytes(torch.tensor(ids,dtype=torch.int32).numpy())).hexdigest(),
                      model=kind,anchors=ANCHORS,real_future_decay_updates=HORIZON,
                      shape=list(rec.states[i,ANCHORS[0]].shape),dtype=str(rec.states[i,ANCHORS[0]].dtype),
                      writes_per_layer=b.writes[i],next_reads_per_layer=b.reads[i],
                      native_core_calls=dict(b.calls),prefill_tokens=ANCHORS[0],actual_seconds=time.monotonic()-tic)
            save_json(receipt,meta);print("captured",d["id"],round(meta["actual_seconds"],1),flush=True)
        del cache,rec,records,b,logits
    save_json(base/"complete.json",dict(model=model.identity,geometry_sha256=digest(geometry),
        documents={d["id"]:digest(base/(d["id"]+".pt")) for d in docs}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=("gdn","kda"))
    main(ap.parse_args().model)
