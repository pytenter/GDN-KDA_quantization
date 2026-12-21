"""Extract only the published tiny-base MTP layer; the tiny target is opened read-only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
from urllib.request import Request, urlopen

ROOT=Path("/srv/recurrent-aux/kda-176k-20261202")
OUT=ROOT/"stage0-w16-20261203"/"draft-ling"
TARGET=ROOT/"assets/models/Ling-3.0-tiny"
BASE="https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny-base/resolve/"
FILES={
 "config.json":("eebfde7574f9c3715ba1c92c9977ff50cd3bb49b","a34a15f2707e6480f3142d992b82632147aa61c7551971b1520626a7f6e71a84"),
 "tokenizer.json":("75d8e3cb6af2d77c78ed397f2be070bf6b34a912","69b270ecab6ec613830ac2ca66e020af842ea1a81a97e4e2bf47142c911c68d8"),
 "model.safetensors.index.json":("b4b8264f5fc7d038203cb05ef0a526d7b03e7cbb","6f809ca0dea93163828a87a1d049592abe9dce5afab2aa27a2a75e7c93233581"),
 "model-00001-of-00002.safetensors":("7c70f30ec64955ae4f16eaa134ba2b53674d7197","ccf1675dec20ca8e8e17da72f1f432fe7e19ed2576bd98f67716348c42f17738"),
 "model-00002-of-00002.safetensors":("1ece3957cf636c7c86e4db21d51da10c6d0ac3ae","88536b21a7bc58a65d0c7006b16ab50c39a699591cd781336ade259a8b79f9a4")}
sha=lambda b:hashlib.sha256(b).hexdigest()
def fetch(name,bounds=None):
    url=BASE+FILES[name][0]+"/"+name
    headers={}
    if bounds:
        a,b=bounds
        headers["Range"]=f"bytes={a}-{b-1}"
        url+=f"?range={a}-{b-1}"
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers=headers),timeout=60) as r:
                if bounds:
                    assert r.status==206 and r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
                x=r.read()
                if bounds:assert len(x)==b-a
                else:assert sha(x)==FILES[name][1]
                return x
        except (OSError,TimeoutError):
            if attempt==2:raise
            time.sleep(1+attempt)
def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    final=OUT/"tiny-base-mtp.safetensors"
    meta=OUT/"compatibility.json"
    if meta.exists() and final.exists():
        assert sha(final.read_bytes())==json.loads(meta.read_text())["sidecar_sha256"]
        return
    cfg,tok,index=(json.loads(fetch(n)) for n in ("config.json","tokenizer.json","model.safetensors.index.json"))
    target,tokens=(json.loads((TARGET/n).read_bytes()) for n in ("config.json","tokenizer.json"))
    for k in ("num_hidden_layers","hidden_size","vocab_size","num_attention_heads"):
        assert target[k]==cfg[k],k
    assert cfg["num_nextn_predict_layers"]==1 and target["num_nextn_predict_layers"]==0
    assert tok["model"]==tokens["model"]
    specials=lambda t:{(x["id"],x["content"]) for x in t["added_tokens"]}
    diff=sorted(specials(tok)^specials(tokens))
    prefix=f"model.layers.{cfg['num_hidden_layers']}."
    weights={k:v for k,v in index["weight_map"].items() if k.startswith(prefix)}
    assert len(weights)==403
    header={};ranges=[];offset=0;header_hashes={}
    for name in sorted(set(weights.values())):
        length=struct.unpack("<Q",fetch(name,(0,8)))[0]
        assert 0<length<32_000_000
        raw=fetch(name,(8,8+length));header_hashes[name]=sha(raw)
        table=json.loads(raw)
        selected=sorted(((table[k]["data_offsets"],k) for k,v in weights.items() if v==name))
        for (low,high),k in selected:
            t=table[k];size=high-low
            assert size==math.prod(t["shape"])*{"BF16":2,"F32":4}[t["dtype"]]
            header[k]={**t,"data_offsets":[offset,offset+size]}
            absolute=8+length+low
            if ranges and ranges[-1][0]==name and ranges[-1][2]==absolute and ranges[-1][2]-ranges[-1][1]+size<=16<<20:
                ranges[-1][2]+=size
            else:
                ranges.append([name,absolute,absolute+size,offset])
            offset+=size
    hb=json.dumps(header,separators=(",",":")).encode()
    hb+=b" "*(-len(hb)%8)
    with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(struct.pack("<Q",len(hb))+hb);f.truncate(8+len(hb)+offset);f.flush()
            def write_span(item):
                name,lo,hi,at=item
                b=fetch(name,(lo,hi))
                assert os.pwrite(f.fileno(),b,8+len(hb)+at)==len(b)
                return sha(b)
            with ThreadPoolExecutor(max_workers=4) as pool:
                hashes=list(pool.map(write_span,ranges))
            os.fsync(f.fileno());os.replace(tmp,final)
        finally:
            tmp.unlink(missing_ok=True)
    stamp=dict(source="inclusionAI/Ling-3.0-tiny-base",hf_revision="bab7297fa02713af237e378bf21107718b8e0e1a",
               files=FILES,input_header_sha256=header_hashes,range_sha256=hashes,
               target=str(TARGET),target_config_sha256=sha((TARGET/"config.json").read_bytes()),
               target_index_sha256=sha((TARGET/"model.safetensors.index.json").read_bytes()),
               added_token_differences=diff,identical_BPE_model=True,target_tokenizer_used_for_both=True,
               target_vocab=cfg["vocab_size"],target_hidden=cfg["hidden_size"],mtp_tensor_count=len(header),
               tensor_bytes=offset,sidecar_sha256=sha(final.read_bytes()),runtime_compatibility="requires real replay")
    atomic(meta,(json.dumps(stamp,sort_keys=True)+"\n").encode())
    print("draft-only file ready",len(header),offset,stamp["sidecar_sha256"],flush=True)

if __name__=="__main__":main()
