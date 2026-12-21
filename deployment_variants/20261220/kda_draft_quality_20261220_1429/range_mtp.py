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

import sys
ID=sys.argv[1]
META=json.load(open('fixed/sources.json'))[ID]
FILES=META['files']
BASE='https://modelscope.cn/models/'+META['repo']+'/resolve/'
OUT=Path('models')/ID
TARGET=Path(os.environ['P2_TARGET'])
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
    final=OUT/"model-mtp.safetensors"
    meta=OUT/"compatibility.json"
    if meta.exists() and final.exists():
        assert sha(final.read_bytes())==json.loads(meta.read_text())["sidecar_sha256"]
        return
    if ID=='D':
        for name in FILES:
            f=OUT/name
            if not f.exists():atomic(f,fetch(name))
            assert sha(f.read_bytes())==FILES[name][1]
        print('verified D',META['hf']);return
    cfg,index=(json.loads(fetch(n)) for n in ('config.json','model.safetensors.index.json'))
    target=json.load(open(TARGET/'config.json'))
    for k in ('num_hidden_layers','hidden_size','vocab_size','num_attention_heads'):
        assert target[k]==cfg[k],k
    assert cfg['num_nextn_predict_layers']==1 and target['num_nextn_predict_layers']==0
    for name in Path(os.environ['P2_DRAFT']).iterdir():
        if name.name=='model-mtp.safetensors' or not name.is_file():continue
        x=OUT/name.name
        if not x.exists():x.symlink_to(name.resolve())
        assert x.samefile(name)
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
    stamp=dict(source=META['repo'],hf_revision=META['hf'],files=FILES,input_header_sha256=header_hashes,range_sha256=hashes,
               target_config_sha256=sha((TARGET/'config.json').read_bytes()),mtp_tensor_count=len(header),
               tensor_bytes=offset,sidecar_sha256=sha(final.read_bytes()))
    atomic(meta,(json.dumps(stamp,sort_keys=True)+"\n").encode())
    print("draft-only file ready",len(header),offset,stamp["sidecar_sha256"],flush=True)

if __name__=="__main__":main()
