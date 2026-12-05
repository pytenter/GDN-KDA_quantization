"""Ordinary Ling 0C sampler with a LeapQuant-format checkpoint and disjoint queues."""
import argparse
from array import array
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from endpoint_protocol import ints_sha
from prepare import ARM, NATIVE_256, UPSTREAM
from study import digest, panel, read, save_json

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["LEAP_RUN"])
SLOT = os.environ["LEAP_SLOT"]
OUT = ROOT / "slots" / SLOT
ATTEMPT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
BASE = Path(os.environ["LING_DEPLOY_ROOT"])
PROTOCOL = ROOT / "native_256k_protocol.json"
UUID = os.environ["CUDA_VISIBLE_DEVICES"]


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def checkpoint_hashes(layers):
    return {str(i): [fingerprint(x) for x in l.codec.fields()] for i,l in layers.items()}


def clocks(layers):
    return torch.cat([l.codec.window.clock for l in layers.values()]).cpu().tolist()


def qualify(wrapper, tok, layers, graph):
    from kda_fused_audit import FixedBatch
    from qualify_codec import fixture
    independent = fixture()
    doc = next(d for d in panel() if d["role"] == "holdout")
    ids = tok(doc["text"], add_special_tokens=False).input_ids[:131]
    assert len(ids) == 131
    execution = {}
    shadow = {}
    runner = wrapper.torch_runner
    for mode in ("eager", "graph"):
        counter = []
        execute = graph.execute
        def tracked(*a, **kw):
            counter.append(1)
            return execute(*a, **kw)
        with contextlib.ExitStack() as stack:
            if mode == "eager":
                stack.enter_context(patch.object(runner, "decode_cuda_graph_runner", None))
                for i in (min(layers), max(layers)):
                    layers[i].shadow = {}
            else:
                stack.enter_context(patch.object(graph, "execute", tracked))
            batch = FixedBatch(wrapper, tok, ids[:96])
            sampled, logits = batch.extend()
            rows = []
            for j in range(35):
                if j:
                    sampled, logits = batch.decode(ids[95+j])
                assert torch.isfinite(logits).all() and clocks(layers) == [j]*18
                row = dict(step=j, logits_sha256=fingerprint(logits), sampled=int(sampled.item()))
                if j in (0, 15, 16, 17, 31, 32, 33):
                    row["checkpoints"] = checkpoint_hashes(layers)
                rows.append(row)
            if mode == "eager":
                for i in (min(layers), max(layers)):
                    shadow[str(i)] = {k:v for k,v in layers[i].shadow.items() if k != "state"}
                    layers[i].shadow = None
            else:
                assert len(counter) == 34, len(counter)
            execution[mode] = rows
    save_json(ATTEMPT/"fixed_tokens.json", dict(document=doc["id"], document_sha=doc["sha"],
              input_ids_sha=ints_sha(ids), positions=execution, independent_real_layer_reference=shadow))
    different = [e["step"] for e,g in zip(execution["eager"],execution["graph"]) if e != g]
    assert not different, ("eager/graph divergence", different)
    assert all(x["checkpoints"] == execution["graph"][0]["checkpoints"]
               for x in execution["graph"] if x["step"]==15)
    for boundary, prev in [(16,15),(32,31)]:
        before = execution["graph"][prev]["checkpoints"]
        after = execution["graph"][boundary]["checkpoints"]
        assert all(before[k][0] != after[k][0] for k in before)
    return dict(gpu=UUID, synthetic=independent, forced_positions=35, decode_graph_replays=34,
                all_layers=len(layers), paired_state_and_logits_exact=True,
                real_shadow_layers=sorted(shadow), fixed_tokens_sha=digest(ATTEMPT/"fixed_tokens.json"))


def produce(wrapper, tok, layers, graph, row, seed, dest, config):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    wrapper.clear()
    for conv in wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache.conv:
        conv.zero_()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cap, ids = row["cap"], row["ids"]
    assert len(ids)+cap+512 == 262144 and ints_sha(ids)==row["prompt_sha"]
    p = SamplingParams(temperature=config["temperature"], top_p=config["top_p"], top_k=config["top_k"],
                       repetition_penalty=config["repetition_penalty"], sampling_seed=seed, max_new_tokens=cap)
    p.normalize(tok)
    req = Req(rid=f"{ARM}-{row['id']}-{seed}", origin_input_text=row["prompt"], origin_input_ids=array("q",ids),
              sampling_params=p, return_logprob=True, eos_token_ids={config["EOS"]}, vocab_size=157184)
    req.tokenizer = tok
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.logprob_start_len = -1
    req.set_extend_range(0, len(ids))
    graph_calls = 0
    execute = graph.execute
    def tracked(*a, **kw):
        nonlocal graph_calls
        graph_calls += 1
        return execute(*a, **kw)
    started = time.monotonic()
    with patch.object(graph, "execute", tracked):
        nxt, logits, batch = wrapper.extend([req])
        assert int(batch.sampling_info.sampling_seed.item())==seed and batch.sampling_info.top_ks.item()==20
        assert abs(batch.sampling_info.top_ps.item()-.95)<1.e-6
        assert clocks(layers)==[0]*18
        decode_start = time.monotonic()
        while True:
            n = len(req.output_ids) + 1
            if not torch.isfinite(logits).all():
                raise FloatingPointError((row["id"], seed, n))
            req.output_ids.append(int(nxt.item()))
            req.update_finish_state()
            if n in (1,16,32,64) or n % 256 == 0:
                save_json(dest/"progress.json", dict(question=row["id"], seed=seed, tokens=n, gpu=UUID,
                    elapsed_seconds=time.monotonic()-started, decode_seconds=time.monotonic()-decode_start,
                    graph_replays=graph_calls))
            if req.finished():
                break
            assert n < cap
            feed = torch.tensor(req.output_ids[-1:], dtype=torch.int64, device="cuda")
            nxt, logits = wrapper.decode(feed, batch)
    elapsed = time.monotonic()-started
    tokens = list(req.output_ids)
    assert graph_calls==len(tokens)-1 and clocks(layers)==[graph_calls]*18
    assert int(batch.seq_lens_cpu[0])==len(ids)+len(tokens)-1
    native_finish = type(req.finished_reason).__name__
    eos = config["EOS"]
    assert ((native_finish=="FINISH_MATCHED_TOKEN" and tokens[-1]==eos and eos not in tokens[:-1]) or
            (native_finish=="FINISH_LENGTH" and len(tokens)==cap and eos not in tokens))
    return dict(scope="formal", method=ARM, model="kda", question=row["id"], seed=seed, cap=cap,
        protocol_sha256=NATIVE_256, plan_sha256=digest(ROOT/"plan.json"), source_sha256=digest(HERE/"SHA256SUMS"),
        gpu=UUID, qualification_sha256=digest(ATTEMPT/"qualified.json"), native_finish=native_finish,
        end="eos" if tokens[-1]==eos else "length", prompt_sha256_int64le=row["prompt_sha"],
        output_ids=tokens, token_sha256_int64le=ints_sha(tokens), stop_ids=[eos],
        raw_text=tok.decode(tokens, skip_special_tokens=True), elapsed_seconds=elapsed,
        decode_seconds=time.monotonic()-decode_start, graph_replays=graph_calls, w16_flushes_per_layer=graph_calls//16)


def score(dest):
    cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    subprocess.run([sys.executable, "-B", str(HERE/"score_unit.py"), str(dest)], env=cpu, check=True)


@torch.inference_mode()
def run():
    import sglang
    import triton
    import sglang.benchmark.one_batch as bench
    import spec_adapter
    from host55_router import install as install_router
    from leap_layer import install
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import publish

    assert digest(PROTOCOL)==NATIVE_256 and torch.cuda.device_count()==1
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==UUID
    assert read(BASE/"ops/models-ready.json")["gpu"] == UUID
    assert torch.cuda.get_device_capability()==(8,9)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    install_router()
    install()
    protocol = read(PROTOCOL)
    plan = read(ROOT/"plan.json")
    assert plan["arm"]==ARM and plan["upstream_commit"]==UPSTREAM and plan["paired_protocol_sha256"]==NATIVE_256
    assert plan["slots"][SLOT] and len(plan["slots"][SLOT])==20
    cfg = read(BASE/"source/gpu2/run/kda_cuda_graph/qualification/runtime.json")
    args = list(cfg["common_server_args"])
    for flag in ("--context-length","--max-total-tokens"):
        args[args.index(flag)+1] = str(protocol["context_length"])
    args += ["--model-path",read(BASE/"ops/models-ready.json")["target"],"--host","127.0.0.1","--port","31776"]
    parser=argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    settings=ServerArgs.from_cli_args(parser.parse_args(args))
    def launch(server_args, ports, bench_args, gpu_id, tp_rank):
        assert gpu_id==tp_rank==0
        publish(server_args, role="scheduler")
        bench.initialize_moe_config()
        bench.initialize_fp8_gemm_config()
        bench.initialize_fp4_gemm_config()
        wrapper, tok = bench.load_model(server_args, ports, gpu_id, tp_rank)
        runner = wrapper.torch_runner
        try:
            assert runner.model_config.context_len==262144 and runner.max_total_num_tokens>=262144
            assert spec_adapter.MANAGER.runner is runner
            layers=spec_adapter.MANAGER.layers
            assert len(layers)==18 and read(ATTEMPT/"bound.json")["native_dense_bytes"]==0
            graph=runner.decode_cuda_graph_runner
            assert graph is not None and graph.capture_bs==[1]
            first=next(iter(layers.values())).codec
            tensor_info={name:dict(shape=list(t.shape),dtype=str(t.dtype),bytes=t.untyped_storage().nbytes())
                         for name,t in zip(("int8_residual","sk","sv","u","q"),first.fields())}
            save_json(ATTEMPT/"runtime.json", dict(gpu=UUID, name=torch.cuda.get_device_name(), args=args,
                capacity=int(runner.max_total_num_tokens), sglang=sglang.__version__, triton=triton.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, layers=sorted(layers), checkpoint=tensor_info,
                within_window=first.window.memory(), source_sha256=digest(HERE/"SHA256SUMS"), upstream=UPSTREAM))
            receipt=qualify(wrapper,tok,layers,graph)
            save_json(ATTEMPT/"qualified.json", receipt)
            print("Qualified 18 layers, graphs and W16 boundaries",flush=True)
            for key,seed in plan["slots"][SLOT]:
                dest=OUT/"endpoints"/key/str(seed)
                dest.mkdir(exist_ok=True,parents=True)
                if not (dest/"result.json").exists():
                    print("Formal",key,seed,flush=True)
                    result=produce(wrapper,tok,layers,graph,protocol["cases"][key],seed,dest,protocol["sampler"])
                    save_json(dest/"result.json",result)
                score(dest)
            save_json(OUT/"complete.json",dict(gpu=UUID,arm=ARM, scored=len(plan["slots"][SLOT]),
                records={f"{q}/{s}":digest(OUT/"endpoints"/q/str(s)/"score.json") for q,s in plan["slots"][SLOT]}))
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
    bench.correctness_test=launch
    bench.main(settings,bench.BenchArgs(correctness_test=True,batch_size=(1,),input_len=(32,),output_len=(12,),cut_len=32))


if __name__ == "__main__":
    run()
