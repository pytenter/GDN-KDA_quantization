"""Real RTX 4090 reader cost on archived, causally captured physical slots."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from features import logits_metrics, vocab_entropy
from models import Transform, mode, restore
from plan import write
from policies import History, hibana
from prepare import file_hash, read
from state_read import Ring, benchmark, errors
import state_kernels


METHODS=tuple("BCFGHIJKLMN")


class LiveFeatures:
    def __init__(self,arrays,history,context):
        self.scalers={name:tuple(torch.as_tensor(x,device="cuda") for x in values)
                      for name,values in arrays.items()}
        self.history=torch.as_tensor(history,dtype=torch.float32,device="cuda")[None,:]
        self.context=torch.as_tensor(context,dtype=torch.float32,device="cuda")[None,:]
        self.host_history=torch.empty_like(self.history,device="cpu",pin_memory=True)
        self.host_context=torch.as_tensor(context,dtype=torch.float32).pin_memory().reshape_as(self.context)

    def update(self,feedback):
        self.host_history.copy_(torch.as_tensor(feedback.features(),dtype=torch.float32)[None,:])
        self.history.copy_(self.host_history,non_blocking=True)
        self.context.copy_(self.host_context,non_blocking=True)

    def normalize(self,k,x):
        mean,std=self.scalers[k]
        return ((torch.where(x.isfinite(),x,mean)-mean)/std).clamp(-12,12)

    def project(self,k,x):
        mu,load=self.scalers[k]
        return (x-mu)@load

    def __call__(self,f,method,simple=None):
        draft=logits_metrics(f["draft_logits"])
        lp=draft[:,0].clamp_min(1e-30).log()[None,:]
        p=torch.cat((lp,lp.sum(-1,keepdim=True),lp.amin(-1,keepdim=True),
                     lp.mean(-1,keepdim=True),lp.diff(dim=-1)),1)
        main=self.normalize("p",p)
        if method=="B":
            return main,main
        stats=self.normalize("draft_stats",draft[:,1:6].reshape(1,-1))
        main=torch.cat((main,stats),1)
        if method=="C":
            return main,main
        dh=self.normalize("draft_hidden_scale",self.project("draft_h",f["draft_hidden"]).reshape(1,-1))
        embedding=f["embedding_rows"][f["candidate_ids"]].float()
        em=self.normalize("embedding_scale",self.project("draft_emb",embedding).reshape(1,-1))
        th=self.normalize("target_scale",self.project("target_h",f["target_hidden"].reshape(1,-1)))
        ds=torch.cat((dh,em),1)
        joint=torch.cat((ds,th),1)
        main=torch.cat((main,joint,self.normalize("history",self.history),
                        self.normalize("context",self.context)),1)
        if method=="G":
            simple=self.normalize("state_in",simple.reshape(1,-1))
            result=self.normalize("state_projected",self.project("state_statistics",simple))
            main=torch.cat((main,result),1)
        return main,{"draft":ds,"target":th,"joint":joint,"G":joint}[method]


def live_ring(f,layout):
    wp,origin=map(int,f["ring"])
    shapes=dict(zip(("checkpoint","rawk","rawv","gate","beta"),
                    (layout["checkpoint_shape"],*layout["buffer_shapes"]),strict=True))
    shapes["delta"]=shapes["rawv"]
    buffers={}
    for name,dtype in (("checkpoint",torch.float32),("rawk",torch.bfloat16),("rawv",torch.bfloat16),
                       ("gate",torch.float32),("beta",torch.float32),("delta",torch.bfloat16)):
        buffer=torch.empty(shapes[name],dtype=dtype,device="cuda")
        assert buffer[:,0:1].shape==f[name].shape
        buffer[:,0:1].copy_(f[name])
        buffers[name]=buffer
    assert list(buffers["checkpoint"].stride())==layout["checkpoint_stride"]
    cache=SimpleNamespace(temporal=buffers["checkpoint"],replayssm_rawk=buffers["rawk"],
                          replayssm_rawv=buffers["rawv"],replayssm_g=buffers["gate"],
                          replayssm_beta=buffers["beta"],replayssm_d=buffers["delta"])
    slots=layout["checkpoint_shape"][1]
    pool=SimpleNamespace(mamba_cache=cache,
        replayssm_write_pos=torch.tensor([wp]+[0]*(slots-1),dtype=torch.int32,device="cuda"),
        replayssm_cache_base=torch.tensor([origin]+[0]*(slots-1),dtype=torch.int32,device="cuda"),
        linear_replayssm_cache_len=16,replayssm_spec_fold=False)
    return Ring(pool),cache,wp,origin


def exact_stats(cache,wp,origin):
    x=state_kernels.exact(cache,0,origin,wp,1)[0]
    y=state_kernels.cheap(cache,0,origin,wp,1)[0]
    return torch.cat([b.reshape(-1) for z in (x,y)
                      for b in (z.mean(-2),z.std(-2,correction=0),z.amax(-2))])


def action(p,cost):
    n=1+p.cummin(1).values.cumsum(1)[:,2:]
    return (n/cost).argmax(1)+3

def forecast(features,rr,flush,params):
    tensors={k:torch.tensor(v,dtype=torch.float32,device="cuda") for k,v in params.items()
             if k!="hibana_slope"}
    mark=torch.tensor([flush],dtype=torch.float32,device="cuda")
    def predict():
        ring=rr.write[:1].float()
        design=torch.cat((features.context[0,2:3],features.context[0,1:2],ring,ring.square(),mark))
        d=((design-tensors["mean"])/tensors["scale"])@tensors["beta"]+tensors["intercept"]
        return d.clamp(tensors["lower"],tensors["upper"])
    return predict


def full_method(net,spec,f,features,r,kb,vb,wp,origin,cache,cost):
    method=spec.method
    mode_name = method if method in ("B","C","G") else mode(spec)
    pairs=tuple(map(tuple,spec.pairs))
    indices=r.indices(pairs) if pairs else None
    rank=spec.rank
    kbase=kb[:,:rank]
    vbase=vb[:,:rank]
    if method=="I":
        original=f["native_query"][indices[0].long(),indices[1].long()//(r.hv//r.nk)]
        query=(original/(original.square().sum(-1,keepdim=True)+1e-6).sqrt())[:,None,:].contiguous()
    dummy=f["draft_hidden"][:1,:1]

    def predict(implementation="direct"):
        simple=exact_stats(cache,wp,origin) if method=="G" else None
        x,condition=features(f,mode_name,simple)
        if not pairs:
            return net(x,condition,dummy,dummy).sigmoid()
        if implementation=="materialized":
            matrix,_=r.read(0,indices)
            rms=matrix.square().mean((-1,-2)).sqrt()[None,:]
            value=matrix@query.transpose(1,2) if method=="I" else vbase.T@(matrix@kbase)
            bank=(value[...,0]@vbase)[None,:] if method=="I" else value[None,:]
            return net(x,condition,bank,rms).sigmoid()
        q=query if method=="I" else (net.queries(condition)@kbase.T).expand(len(pairs),-1,-1).contiguous()
        value,parts=r.read(0,indices,q)
        rms=(parts.sum(1)/(r.k*r.v)).sqrt()[None,:]
        y=(value.transpose(-1,-2)@vbase).permute(1,0,2)[None,:]
        if method=="I":
            y=y.expand(-1,4,-1,-1)
        return net.combine(x,y,rms).sigmoid()

    def run(which):
        return action(predict(which),cost())
    return predict,run


def time_cold(fn,flush,repeat=24):
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output=fn()
    graph.replay()
    torch.cuda.synchronize()
    events=[]
    for _ in range(repeat):
        flush.zero_()
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        events.append((a,b))
    events[-1][-1].synchronize()
    return [float(a.elapsed_time(b)) for a,b in events]


def run_stats(call,flush,prepare=None):
    t=benchmark(call,48)
    cold=time_cold(call,flush)
    t.update(cold_graph_ms=float(np.median(cold)),cold_graph_repetitions_ms=cold)
    if prepare is not None:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result=call()
        graph.replay()
        torch.cuda.synchronize()
        start=perf_counter()
        for _ in range(48):
            prepare()
            graph.replay()
            result.cpu()
        t["sync_wall_with_inputs_ms"]=(perf_counter()-start)*1000/48
    else:
        t["sync_wall_with_inputs_ms"]=t["sync_wall_ms"]
    return t


def byte_accounting(spec,wp,k,v,nk,hv):
    pairs=tuple(map(tuple,spec.pairs))
    tracks=len(pairs)
    if spec.method=="G":
        tracks=24*32
        distinct_keys=24*16
    else:
        distinct_keys=len({(l,h//(hv//nk)) for l,h in pairs})
    checkpoint=tracks*k*v*4
    ring=wp*(distinct_keys*k*2+tracks*(v*2+8))
    query_count=1 if spec.method=="I" else 4
    # FMAs count as two operations. Transcendentals, normalization of scalar
    # features, cache traffic and allocator rounding are reported separately.
    projection=2*tracks*v*(k+spec.rank)*query_count
    norm=2*tracks*k*v
    output=tracks*query_count*spec.rank*4
    if tracks:
        replay=tracks*wp*(5*k*v+3*k+2*v)
        if spec.method in "KLM":
            projection+=8*spec.rank*k
    else:
        replay=0
    if spec.method=="G":
        ring+=tracks*v*2
        query_count=0
        output=24*3*(8+6)*4
        projection=2*24*3*(8+6)*64
        norm=8*tracks*k*v
    return dict(checkpoint_bytes=checkpoint,ring_unique_bytes=ring,query_bytes=tracks*query_count*k*4,
                rank_output_bytes=output,replay_approx_flops=replay,
                read_projection_flops=projection,normalization_approx_flops=norm)


@torch.no_grad()
def main(args):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    props=torch.cuda.get_device_properties(0)
    torch.cuda.synchronize()
    manifest=read(args.fit/"manifest.json")
    stage=read(args.root/"results/cost-trace/manifest.json")
    layout=read(args.root/"results/cost-trace/layout.json")
    assert props.name==stage["gpu"] and "GPU-"+str(props.uuid).removeprefix("GPU-")==stage["gpu_uuid"]
    arrays=Transform.from_file(args.fit/"transform.npz").arrays
    with np.load(args.root/"basis.npz",allow_pickle=False) as basis:
        kb,vb=[torch.as_tensor(basis[i],device="cuda") for i in ("key","value")]
    cases={p["key"]:p for p in read(args.root/"results/cost-trace/plan.json")["prompts"]}
    cost_table=read(args.fit/"benchmark-cost-models.json")
    cpu_reference=read(args.fit/"benchmark-cpu-reference.json")
    flush=torch.empty(128*1024*1024,dtype=torch.uint8,device="cuda")
    fixtures=args.root/"results/cost-trace/profile"
    results=[]
    validation=[]
    same_fixture_check=[]
    entropies=[]
    dloop=[]
    hoc=[]
    for source in sorted(fixtures.glob("*.npz")):
        receipt=read(source.with_suffix(".json"))
        assert file_hash(source)==receipt["sha256"]
        with np.load(source,allow_pickle=False) as payload:
            f={i:torch.as_tensor(payload[i],device="cuda") for i in payload.files
               if i not in ("key","position","ring")}
            f["ring"]=payload["ring"]
            key,pos=str(payload["key"]),int(payload["position"])
        assert key==receipt["key"] and pos==receipt["position"]
        # Only the actually accessed rows are needed in the original BF16 vocabulary layout.
        f["candidate_ids"]=f["draft_logits"].argmax(-1)
        f["embedding_rows"]=torch.empty((f["draft_logits"].shape[-1],f["draft_embedding"].shape[-1]),
                                        dtype=torch.bfloat16,device="cuda")
        f["embedding_rows"][f["candidate_ids"]]=f["draft_embedding"].to(torch.bfloat16)
        data=read(args.root/"results/cost-trace/history"/f"{key}.json")
        feedback=History()
        for past in data:
            if past["position"]>=pos:
                break
            feedback.observe(3,past["accepted"],past["committed"])
        physical=read(args.root/"archive/results/dense/prefixes"/f"{key}.json")
        audit=next(row for row in physical if row["position"]==pos)
        g=cases[key]["group"]
        length=cases[key]["prompt_tokens"]
        context=[np.log1p(length),np.log1p(pos),np.log1p(length+pos),
                 np.log1p(feedback.total),g=="speed32"]
        features=LiveFeatures(arrays,feedback.features(),context)
        rr,cache,wp,origin=live_ring(f,layout)
        m=cost_table[g]
        cost=forecast(features,rr,audit["physical_ring"][2],m)
        update=lambda:features.update(feedback)
        t=perf_counter()
        for _ in range(6000):
            hibana(feedback.q,m["hibana_slope"])
        hoc.append((perf_counter()-t)/6)
        entropies.append(benchmark(lambda:vocab_entropy(f["draft_logits"][-1:]),96))
        dloop.append(benchmark(lambda:(f["draft_logits"].amax(-1)-
            f["draft_logits"].logsumexp(-1)).sum()>-.4,96))
        for method in METHODS:
            filename=args.fit/f"{method}-446.pt"
            digest=next(p["sha256"] for p in manifest["probe_checkpoints"][method]["weights"] if p["name"]==filename.name)
            assert file_hash(filename)==digest
            net,spec,seed=restore(filename,"cuda")
            predict,execute=full_method(net,spec,f,features,rr,kb,vb,wp,origin,cache,cost)
            current=predict()
            anchor=f"{key}@{pos}"
            if anchor in cpu_reference[method]:
                expected=torch.as_tensor(cpu_reference[method][anchor],device="cuda").view_as(current)
                note=errors(expected,current)
                same_fixture_check.append(dict(method=method,fixture=source.stem,probability=note,
                    same_action=int(action(expected,cost()))==int(action(current,cost()))))
            base=dict(method=method,fixture=source.stem,key=key,position=pos,heads=len(spec.pairs),
                      rank=spec.rank,norm=spec.norm,ring_count=wp,params=sum(p.numel() for p in net.parameters()),
                      **byte_accounting(spec,wp,rr.k,rr.v,rr.nk,rr.hv))
            update_inputs=None if method in ("B","C") else update
            results.append(dict(**base,path="live",**run_stats(lambda:execute("direct"),flush,update_inputs)))
            if spec.pairs:
                reference=predict("materialized")
                torch.testing.assert_close(current,reference,rtol=5e-5,atol=5e-6)
                d1,d2=int(action(current,cost())),int(action(reference,cost()))
                validation.append(dict(method=method,fixture=source.stem,probability=errors(reference,current),
                                       direct_k=d1,materialized_k=d2,action_equal=d1==d2))
                results.append(dict(**base,path="materialized",**run_stats(lambda:execute("materialized"),flush,update_inputs)))
            print("READER_GPU_COST",source.stem,method,results[-1]["graph_ms"],flush=True)
        for ablation_name,checkpoint in manifest["ablation_checkpoints"].items():
            filename=args.fit/checkpoint["path"]
            assert file_hash(filename)==checkpoint["sha256"]
            net,spec,_=restore(filename,"cuda")
            predict,execute=full_method(net,spec,f,features,rr,kb,vb,wp,origin,cache,cost)
            reference=predict("materialized")
            current=predict()
            torch.testing.assert_close(current,reference,rtol=5e-5,atol=5e-6)
            d1,d2=int(action(current,cost())),int(action(reference,cost()))
            validation.append(dict(method=ablation_name,fixture=source.stem,probability=errors(reference,current),
                                   direct_k=d1,materialized_k=d2,action_equal=d1==d2))
            results.append(dict(method=ablation_name,fixture=source.stem,key=key,position=pos,
                path="ablation",layout=spec.layout,heads=len(spec.pairs),rank=spec.rank,norm=spec.norm,
                ring_count=wp,params=checkpoint["params"],**byte_accounting(spec,wp,rr.k,rr.v,rr.nk,rr.hv),
                **run_stats(lambda:execute("direct"),flush,update)))
            print("READER_GPU_ABLATION",source.stem,ablation_name,results[-1]["graph_ms"],flush=True)
        del f,rr,cache
    assert len({r["fixture"] for r in results})>=2
    write(args.output,dict(methods=results,validation=validation,frozen_cpu_probability_checks=same_fixture_check,
          device=props.name,gpu_uuid=stage["gpu_uuid"],
          cuda=torch.version.cuda,torch=torch.__version__,fit_manifest=file_hash(args.fit/"manifest.json"),
          fixture_receipts=[read(p) for p in sorted(fixtures.glob("*.json"))],
          entropy={k:float(np.median([item[k] for item in entropies])) for k in entropies[0]},
          dloop={k:float(np.median([item[k] for item in dloop])) for k in dloop[0]},
          cpu_controls={"hibana_ms":float(np.median(hoc))},
          accounting="Requested unique checkpoint/ring operands, not hardware DRAM counters. The warm predictor includes live vocabulary and embeddings, forecast, device choice and a scalar copy. sync_wall_with_inputs includes recomputing and transferring available history and context for methods that consume them. The cold event separates a 128 MiB cache eviction from the graph interval."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("fit",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
