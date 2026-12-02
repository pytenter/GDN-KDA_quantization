"""Full-graph Qwen decode with the original GDN codec, sampler and per-request state."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import time

import torch
import gdn_sglang as eager
from endpoint_protocol import FORMAL, ints_sha
from mixed import Packed, pack
from plans import methods
from study import ROOT, digest, panel, read, save_json

HERE = Path(__file__).resolve().parent
BASE = ROOT/"run/gdn_sglang"
OUT = ROOT/"run/gdn_cuda_graph"
QUAL = OUT/"qualification"


def flags(original):
    result = list(original)
    assert result.count("--disable-cuda-graph") == 1
    i = result.index("--disable-cuda-graph")
    config = {"decode":{"backend":"full","bs":[1],"max_bs":1},"prefill":{"backend":"disabled"}}
    result[i:i+1] = ["--cuda-graph-config",json.dumps(config,separators=(",",":"))]
    return result


@contextmanager
def defer_capture():
    from sglang.srt.model_executor.model_runner import ModelRunner
    original = ModelRunner.init_cuda_graphs
    def defer(runner, capture_decode_cuda_graph=True):
        return original(runner, capture_decode_cuda_graph=False)
    with patch.object(ModelRunner,"init_cuda_graphs",defer):
        yield


def identity():
    import sglang
    parent = read(BASE/"qualification/qualified.json")
    parent_run = read(BASE/"qualification/sglang_speed.json")["runtime"]
    assert parent_run["backend_id"] == parent["backend_id"] and parent["benchmark_sha256"] == digest(BASE/"qualification/sglang_speed.json")
    assert digest(ROOT/"gdn_sglang.py") == parent_run["source_sha256"]["gdn_sglang.py"]
    native = Path(sglang.__file__).parent/"srt/model_executor"
    sources = [HERE/"entry.patch",HERE/"gdn_graph.py",HERE/"gdn_sglang_graph.py",native/"model_runner.py",
               native/"model_runner_components/cuda_graph_setup.py",native/"runner/decode_cuda_graph_runner.py"]
    return dict(parent_backend_id=parent["backend_id"],graph_sources={f.name:digest(f) for f in sources},
                graph_mode="SGLang full decode CUDA Graph",graph_batch_size=1)


class GraphBank(eager.RequestBank):
    def __init__(self,model,method,fit):
        super().__init__(model,method,fit)
        self.wrapper = model.graph_wrapper
        self.runner = self.wrapper.torch_runner
        self.shape = model.shape
        self.position = {layer:idx for idx,layer in enumerate(self.layers)}
        self.counts = torch.zeros(len(self.layers),device="cuda",dtype=torch.int32)
        self.slots = {}
        self.replays = 0
        self.recording = False

    def hook(self,name,native,dispatcher,kw):
        layer = self.layer
        if name != "extend" and not self.recording:
            raise RuntimeError(f"GDN decode fell back to eager at layer {layer}")
        result = super().hook(name,native,dispatcher,kw)
        if name == "extend":
            slot = self.slots[layer]
            if self.full:
                slot.copy_(self.fp[layer])
                self.fp[layer] = slot
            else:
                codec = self.codecs[layer]
                for field in ("codes","high","scale"):
                    getattr(slot,field).copy_(getattr(codec.packed,field))
                codec.packed = slot
        else:
            self.counts[self.position[layer]].add_(1)
        return result

    def __enter__(self):
        super().__enter__()
        self.eager_runner = self.runner.decode_cuda_graph_runner
        try:
            zero = torch.zeros(self.shape,device="cuda",dtype=torch.float32)
            for i in self.layers:
                if self.full:
                    self.fp[i] = self.slots[i] = zero.unsqueeze(0).clone()
                else:
                    codec = self.codecs[i]
                    codec.packed = self.slots[i] = pack(zero,codec.part)
            del zero
            self.writes.update(self.layers)
            rng = torch.cuda.get_rng_state()
            self.recording = True
            self.runner.init_decode_cuda_graph()
            torch.cuda.synchronize()
            self.recording = False
            graph = self.runner.decode_cuda_graph_runner
            assert graph is not None and graph.capture_bs == [1]
            execute = graph.execute
            self.stack.enter_context(patch.object(graph,"execute",lambda *a,**kw:self.replay(execute,*a,**kw)))
            self.fp.clear()
            for codec in self.codecs.values():
                codec.packed = None
            self.counts.zero_()
            self.reads.clear()
            self.writes.clear()
            torch.cuda.set_rng_state(rng)
            return self
        except BaseException:
            self.runner.decode_cuda_graph_runner = self.eager_runner
            self.stack.close()
            raise

    def replay(self,execute,*args,**kwargs):
        assert len(self.writes) == len(self.layers)
        result = execute(*args,**kwargs)
        self.replays += 1
        self.reads.update(self.layers)
        self.writes.update(self.layers)
        return result

    def check(self,steps):
        assert self.replays == steps-1
        if self.counts.cpu().tolist() != [self.replays]*len(self.layers):
            raise RuntimeError("GPU recurrent-write counters differ from native graph replays")
        return super().check(steps)

    def __exit__(self,*exc):
        self.runner.decode_cuda_graph_runner = self.eager_runner
        self.stack.close()


def tensor_hash(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


def saved_state(bank):
    res = {}
    for i in bank.layers:
        value = bank.fp[i] if bank.full else bank.codecs[i].packed
        fields = vars(value) if isinstance(value,Packed) else {"fp32":value}
        res[str(i)] = {name:tensor_hash(tensor) for name,tensor in fields.items()}
    return res


def fixed(wrapper,tok,model,fit,method,cls,ids,prefix,steps,seed,*,timing):
    sampler = eager.official()
    sampler.setup_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    warpers = sampler.build_warpers()
    rows = []
    with cls(model,method,fit) as bank:
        batch = eager.Batch(wrapper,tok,ids[:prefix],steps+32)
        logits = batch.extend(ids[:prefix])
        seen = torch.zeros_like(logits,dtype=torch.bool)
        warm = 8 if timing else 0
        for j in range(warm+steps+1):
            if timing and j == warm:
                torch.cuda.synchronize()
                start = time.perf_counter()
            if not torch.isfinite(logits).all():
                raise FloatingPointError((method.label,j))
            token,_ = sampler.sample_next(warpers,logits,seen,rng)
            sampled = int(token.item())
            if not timing:
                record = {"step":j,"logits":tensor_hash(logits),"sampled":sampled}
                if j in (0,1,16,steps):
                    record["state"] = saved_state(bank)
                rows.append(record)
            if j == warm+steps:
                break
            drive = torch.tensor([[ids[prefix+j]]],dtype=torch.int64,device="cuda")
            seen.scatter_(1,drive,True)
            logits = batch.decode(drive.flatten(),prefix+j)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start if timing else None
        bank.check(1+warm+steps)
        if timing:
            return dict(steps=steps,seconds=elapsed,tokens_per_second=steps/elapsed,
                        final_logits=tensor_hash(logits),sampled=sampled)
    return rows


@torch.inference_mode()
def qualify(wrapper,tok,model,fit,runtime):
    parent = read(BASE/"qualification/sglang_speed.json")["runtime"]
    assert runtime["gpu"] == parent["gpu"] and runtime["args"] == flags(parent["args"])
    for key in ("protocol_sha256","sampler_sha256","masks_sha256","weight_index_sha256","config_sha256","pool"):
        assert parent[key] == runtime[key],key
    assert runtime["pool"]["old_storage_released"] and not runtime["pool"]["permanent_marker_bytes"]
    save_json(QUAL/"runtime.json",runtime)
    plans = methods("gdn")
    labels = FORMAL["gdn"]
    docs = [d for d in panel() if d["role"]=="holdout"][:2]
    rows,speeds = {},{}
    for idx,doc in enumerate(docs):
        ids = tok(doc["text"],add_special_tokens=False).input_ids[:256]
        steps = 64 if idx==0 else 32
        for label in labels if idx==0 else ("FP","H_col_16","H_row_c_16","DAMP16"):
            key=doc["id"]+"/"+label
            a = fixed(wrapper,tok,model,fit,plans[label],eager.RequestBank,ids,96,steps,idx+1,timing=False)
            b = fixed(wrapper,tok,model,fit,plans[label],GraphBank,ids,96,steps,idx+1,timing=False)
            if a != b:
                j=next(j for j,(x,y) in enumerate(zip(a,b)) if x!=y)
                save_json(QUAL/"difference.json",dict(key=key,step=j,eager=a[j],graph=b[j]))
                raise RuntimeError(("GDN fixed-token graph mismatch",key,j))
            rows[key]=dict(steps=steps,seed=idx+1,ids_sha256=ints_sha(ids[:96+steps]),positions=b,exact=True)
            save_json(QUAL/"replay.json",rows)
            print("GDN fixed-token parity",key,steps,flush=True)
    short = tok(docs[0]["text"],add_special_tokens=False).input_ids[:256]
    anchor = BASE/"endpoints/formal/aime26_01/1/FP"
    assert read(anchor/"validated.json")["sha256"]==digest(anchor/"result.json")
    protocol = read(BASE/"endpoint_protocol.json")
    long_ids = protocol["cases"]["aime26_01"]["ids"]+read(anchor/"result.json")["output_ids"]
    for prefix,ids,group in ((96,short,labels),(4096,long_ids,("H_col_16","H_row_c_16"))):
        assert len(ids)>=prefix+56
        for label in group:
            a=fixed(wrapper,tok,model,fit,plans[label],eager.RequestBank,ids,prefix,48,1,timing=True)
            b=fixed(wrapper,tok,model,fit,plans[label],GraphBank,ids,prefix,48,1,timing=True)
            assert (a["final_logits"],a["sampled"])==(b["final_logits"],b["sampled"]),(prefix,label)
            key=f"{prefix}/{label}"
            speeds[key]=dict(eager=a,graph=b,ids_sha256=ints_sha(ids[:prefix+56]),speedup=b["tokens_per_second"]/a["tokens_per_second"])
            save_json(QUAL/"speed.json",speeds)
            print("GDN graph paired speed",key,a["tokens_per_second"],b["tokens_per_second"],flush=True)
    save_json(QUAL/"qualified.json",dict(backend_id=runtime["backend_id"],parent_backend_id=runtime["parent_backend_id"],
        gpu=runtime["gpu"],protocol_sha256=runtime["protocol_sha256"],methods=labels,layers=len(model.layers),
        runtime_sha256=digest(QUAL/"runtime.json"),replay_sha256=digest(QUAL/"replay.json"),speed_sha256=digest(QUAL/"speed.json")))


def admitted(runtime,action):
    cert=read(QUAL/"qualified.json")
    assert cert["backend_id"]==runtime["backend_id"] and runtime==read(QUAL/"runtime.json")
    for key in ("runtime","replay","speed"):
        assert cert[key+"_sha256"] == digest(QUAL/(key+".json"))
    if action=="formal":
        smoke=read(QUAL/"smoke.json")
        assert set(smoke)==set(FORMAL["gdn"])
        for label,record in smoke.items():
            assert digest(OUT/"endpoints/smoke/aime26_01/1"/label/"result.json")==record["sha256"]


def output_base(action,protocol):
    if action=="formal":
        return BASE
    assert action=="smoke"
    save_json(OUT/"endpoint_protocol.json",protocol)
    return OUT


def verify_free_generation(tasks,target):
    rows={}
    for case,label,seed in tasks:
        rel=Path("endpoints/smoke")/case["id"]/str(seed)/label
        old,new=BASE/rel,target/rel
        a,b=read(old/"result.json"),read(new/"result.json")
        assert digest(old/"result.json")==read(old/"validated.json")["sha256"]
        assert digest(new/"result.json")==read(new/"validated.json")["sha256"]
        for key in ("output_ids","token_sha256_int64le","end","cap","seed","stop_ids","writes_per_layer","next_reads_per_layer","actual_state_tensors_one_layer"):
            assert a[key]==b[key],(label,key)
        rows[label]=dict(sha256=digest(new/"result.json"),eager_sha256=digest(old/"result.json"),
                         tokens=len(b["output_ids"]),token_sha256=b["token_sha256_int64le"])
    save_json(QUAL/"smoke.json",rows)
