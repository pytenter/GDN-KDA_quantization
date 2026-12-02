"""Independent rectangular codec oracle and physical storage ledger."""
import argparse
from pathlib import Path
import torch
from mixed import Partitions, pack, unpack, sylvester, ValueBasis
from study import ROOT,save_json


def apply_oracle(x,layout,ids,group,dtype):
    out=torch.empty_like(x)
    for h in range(len(x)):
        hi=set(ids[h].tolist())
        vectors = ([[(k,v) for k in range(x.size(1))] for v in range(x.size(2))]
                   if layout in ("col","row_c") else
                   [[(k,v) for v in range(j,min(j+group,x.size(2)))]
                      for k in range(x.size(1)) for j in range(0,x.size(2),group)])
        for coords in vectors:
            lo=[]
            for k,v in coords:
                if (v if layout=="col" else k) in hi: out[h,k,v]=x[h,k,v].half().float()
                else: lo.append((k,v))
            if lo:
                vals=torch.stack([x[h,k,v] for k,v in lo])
                s=vals.abs().max().clamp_min(1e-12)/127
                if dtype==torch.float16: s=s.clamp(2**-24,65504)
                s=s.to(dtype).float()
                for (k,v),z in zip(lo,vals):out[h,k,v]=torch.round(z/s).clamp(-127,127)*s
    return out


def cases():
    h,k,v=3,7,12
    gen=torch.Generator().manual_seed(7347)
    x=torch.randn(h,k,v,generator=gen)
    x[0,3,:]=39.;x[0,0,:]*=.001;x[1,1,1]=0
    result=[]
    for layout in ("col","row_c","row_r","row_g"):
        n=v if layout=="col" else k
        group=4 if layout=="row_g" else v
        for count in (0,2,n):
            idx=torch.stack([torch.randperm(n,generator=gen)[:count] for _ in range(h)])
            if count==2 and layout=="row_c":idx[0]=torch.tensor([3,5])
            for dt in (torch.float32,torch.float16):
                part=Partitions.make((h,k,v),layout,idx,group,dt)
                packed=pack(x,part);actual=unpack(packed,part,(h,k,v))
                torch.testing.assert_close(actual,apply_oracle(x,layout,idx,group,dt),rtol=0,atol=0)
                for z in vars(packed).values():assert z.numel()*z.element_size()==z.untyped_storage().nbytes()
                assert packed.high.numel()+packed.codes.numel()==x.numel()
                result.append([layout,count,str(dt)])
    x=torch.tensor([[[127.,0.5,1.5,2.5,-1.5,-2.5,0.,-127.]]])
    p=Partitions.make((1,1,8),"row_r",torch.empty(1,0,dtype=torch.long))
    assert pack(x,p).codes.tolist()==[[[127,0,2,2,-2,-2,0,-127]]]
    return result


def ledger(kind,device):
    heads,layers=(32,24) if kind=="gdn" else (16,18)
    shape=(heads,128,128)
    x=torch.zeros(shape,device=device)
    layouts=("col","row_c","row_g") if kind=="gdn" else ("row_r","row_g")
    rows=[]
    for layout in layouts:
        for n in (0,15,16,17,128):
            ids=torch.arange(n,device=device).expand(heads,-1)
            p=Partitions.make(shape,layout,ids,32 if layout=="row_g" else 128)
            if device=="cuda":torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated() if device=="cuda" else None
            s=pack(x,p);y=unpack(s,p,shape)
            assert torch.equal(y,x)
            mem=s.memory()
            total=sum(t["bytes"] for t in mem.values())
            used={k:t["bytes"] for k,t in mem.items()}
            peak=torch.cuda.max_memory_allocated()-before if device=="cuda" else None
            rows.append(dict(layout=layout,high_count=n,per_layer=used,layer_bytes=total,model_bytes=layers*total,
                logical_bits_per_value=8*total/x.numel(),storage_padding_bytes=total-sum(t.numel()*t.element_size() for t in vars(s).values()),
                request_index_bytes=0,static_index_bytes_per_layer=sum(t.untyped_storage().nbytes() for t in (p.high,p.low)),
                physical_tensors=mem,isolated_pack_unpack_peak_above_input_bytes=peak,
                peak_scope="allocator active bytes above existing input and indices, includes packed result and unpacked output"))
            del s,y
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=("gdn","kda"));ap.add_argument("--device",default="cpu")
    a=ap.parse_args();out=dict(rectangular_oracles=cases(),ledger=ledger(a.model,a.device))
    if a.device=="cuda":
        out["device_uuid"]=str(torch.cuda.get_device_properties(0).uuid)
        out["device_name"]=torch.cuda.get_device_name(0)
    save_json(ROOT/"run"/a.model/("codec_"+a.device+".json"),out)
    print("PASS",len(out["rectangular_oracles"]),len(out["ledger"]))
