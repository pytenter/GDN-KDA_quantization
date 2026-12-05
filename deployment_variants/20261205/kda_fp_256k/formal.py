"""Matched ordinary SGLang one_batch decode, with the target's native FP32 state."""
import argparse
from array import array
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from control import ARM, BASE, GPUS, HERE, PARENT, ROOT, digest, freeze, inputs, read
from endpoint_protocol import ints_sha
from study import panel, save_json


def tensor_hash(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def reset_state(wrapper):
    wrapper.clear()
    cache = wrapper.torch_runner.req_to_token_pool.mamba_pool.mamba_cache
    cache.temporal.zero_()
    for tensor in cache.conv:
        tensor.zero_()
    return cache.temporal


def qualify(wrapper, tok, graph, attempt):
    from kda_fused_audit import FixedBatch
    runner = wrapper.torch_runner
    doc = next(row for row in panel() if row["role"] == "holdout")
    ids = tok(doc["text"], add_special_tokens=False).input_ids[:131]
    assert len(ids) == 131
    runs = {}
    for mode in ("eager", "graph"):
        state = reset_state(wrapper)
        assert state.is_cuda and state.dtype == torch.float32
        assert state.shape[0] == 18 and tuple(state.shape[-3:]) == (16, 128, 128)
        rows = []
        selected_graph = None if mode == "eager" else graph
        with patch.object(runner, "decode_cuda_graph_runner", selected_graph), \
                patch.object(graph, "execute", wraps=graph.execute) as replay:
            fixed = FixedBatch(wrapper, tok, ids[:96])
            for step in range(35):
                sampled, logits = fixed.extend() if step == 0 else fixed.decode(ids[95 + step])
                assert torch.isfinite(logits).all()
                row = dict(step=step, sampled=int(sampled.item()), logits_sha256=tensor_hash(logits))
                if step in (0, 1, 15, 16, 32, 34):
                    indices = runner.req_to_token_pool.get_mamba_indices(fixed.batch.req_pool_indices)
                    active = state.index_select(1, indices.long()).view(18, -1)
                    assert active.size(1) == 16 * 128 * 128
                    assert torch.isfinite(active).all() and active.ne(0).any(dim=1).all()
                    row["state_per_layer_sha256"] = [tensor_hash(layer) for layer in active]
                rows.append(row)
            assert replay.call_count == (34 if mode == "graph" else 0)
        runs[mode] = rows
    save_json(attempt / "fixed_tokens.json", dict(document=doc["id"], prompt_sha=ints_sha(ids[:96]),
              forced_ids_hash=ints_sha(ids[96:130]), runs=runs))
    assert runs["eager"] == runs["graph"], "FP eager/graph held-out replay differs; see fixed_tokens.json"
    prefill, decode = (runs["graph"][j]["state_per_layer_sha256"] for j in (0, 1))
    assert all(a != b for a, b in zip(prefill, decode))
    return dict(positions=35, verified_graph_replays=34, dtype=str(state.dtype), state_shape=list(state.shape),
                state_bytes=state.untyped_storage().nbytes(), native_recurrent_layers=18,
                all_layer_states_and_logits_match=True, trace_sha256=digest(attempt / "fixed_tokens.json"))


def produce(wrapper, tok, graph, case, seed, settings, dest, attempt):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    state = reset_state(wrapper)
    assert state.dtype == torch.float32 and state.shape[0] == 18
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    ids, cap, eos = case["ids"], case["cap"], settings["EOS"]
    assert len(ids) + cap + 512 == 262144 and ints_sha(ids) == case["prompt_sha"]
    sampling = SamplingParams(temperature=settings["temperature"], top_p=settings["top_p"],
        top_k=settings["top_k"], repetition_penalty=settings["repetition_penalty"],
        sampling_seed=seed, max_new_tokens=cap)
    sampling.normalize(tok)
    req = Req(rid=f"{ARM}-{case['id']}-{seed}", origin_input_text=case["prompt"],
              origin_input_ids=array("q", ids), sampling_params=sampling, return_logprob=True,
              eos_token_ids={eos}, vocab_size=157184)
    req.tokenizer = tok
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.logprob_start_len = -1
    req.set_extend_range(0, len(ids))
    # Count replays without retaining a copy of every CUDA call or its inputs.
    replays = 0
    execute = graph.execute
    def track(*args, **kwargs):
        nonlocal replays
        replays += 1
        return execute(*args, **kwargs)

    started = time.monotonic()
    with patch.object(graph, "execute", track):
        nxt, logits, batch = wrapper.extend([req])
        si = batch.sampling_info
        assert int(si.sampling_seed.item()) == seed and si.top_ks.item() == settings["top_k"]
        assert abs(si.top_ps.item() - settings["top_p"]) < 1.e-6
        decode_start = time.monotonic()
        while True:
            n = len(req.output_ids) + 1
            if not torch.isfinite(logits).all():
                raise FloatingPointError((case["id"], seed, n))
            token = int(nxt.item())
            if case["id"] == "aime26_07" and seed == 1 and n == 56:
                top = logits.flatten().float().topk(settings["top_k"])
                save_json(attempt / "q07_seed1_step56.json", dict(
                    prefix_ids=list(req.output_ids), prefix_sha=ints_sha(req.output_ids),
                    next_token=token, top_ids=top.indices.tolist(), top_logits=top.values.tolist(),
                    logits_sha256=tensor_hash(logits)))
            req.output_ids.append(token)
            req.update_finish_state()
            if n in (1, 16, 64) or n % 256 == 0:
                save_json(dest / "progress.json", dict(question=case["id"], seed=seed, tokens=n,
                          graph_replays=replays, elapsed_seconds=time.monotonic() - started,
                          attempt=attempt.name))
            if req.finished():
                break
            assert n < cap
            feed = torch.tensor(req.output_ids[-1:], dtype=torch.int64, device="cuda")
            nxt, logits = wrapper.decode(feed, batch)
    elapsed = time.monotonic() - started
    ids_out = list(req.output_ids)
    native_finish = type(req.finished_reason).__name__
    assert replays == len(ids_out) - 1 and int(batch.seq_lens_cpu[0]) == len(ids) + replays
    assert ((native_finish == "FINISH_MATCHED_TOKEN" and ids_out[-1] == eos and eos not in ids_out[:-1])
            or (native_finish == "FINISH_LENGTH" and len(ids_out) == cap and eos not in ids_out))
    return dict(method=ARM, scope="formal", model="kda", question=case["id"], seed=seed, cap=cap,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], state_dtype="torch.float32", quantized=False,
                protocol_sha256=digest(ROOT / "fp_protocol.json"), source_sha256=digest(HERE / "SHA256SUMS"),
                qualification_sha256=digest(attempt / "qualified.json"), attempt=attempt.name,
                prompt_sha256_int64le=case["prompt_sha"], output_ids=ids_out,
                token_sha256_int64le=ints_sha(ids_out), raw_text=tok.decode(ids_out, skip_special_tokens=True),
                native_finish=native_finish, end="eos" if ids_out[-1] == eos else "length",
                elapsed_seconds=elapsed, decode_seconds=time.monotonic() - decode_start, graph_replays=replays)


@torch.inference_mode()
def main():
    import sglang
    import triton
    import sglang.benchmark.one_batch as bench
    from host55_router import install
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    slot = os.environ["FP_SLOT"]
    attempt = Path(os.environ["FP_ATTEMPT"])
    uuid = GPUS[slot]
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == uuid
    assert "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == uuid
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    install()
    protocol = read(ROOT / "fp_protocol.json")
    assert protocol == inputs()
    paired_attempt = Path((PARENT / "slots" / slot / "current").read_text().strip())
    paired_file = paired_attempt / "runtime.json"
    paired = read(paired_file)
    args = paired["args"]
    assert paired["gpu"] == uuid and paired["torch"] == torch.__version__
    assert paired["sglang"] == sglang.__version__ and paired["triton"] == triton.__version__
    assert paired["cuda"] == torch.version.cuda
    assert args[args.index("--model-path") + 1] == read(BASE / "ops/models-ready.json")["target"]
    assert args[args.index("--mamba-ssm-dtype") + 1] == "float32"
    assert args[args.index("--dtype") + 1] == "bfloat16"
    assert not any(arg.startswith("--speculative") for arg in args)
    cli = argparse.ArgumentParser()
    ServerArgs.add_cli_args(cli)
    cfg = ServerArgs.from_cli_args(cli.parse_args(args))

    def launch(server_args, ports, bench_args, gpu_id, tp_rank):
        assert gpu_id == tp_rank == 0
        publish(server_args, role="scheduler")
        bench.initialize_moe_config()
        bench.initialize_fp8_gemm_config()
        bench.initialize_fp4_gemm_config()
        wrapper, tok = bench.load_model(server_args, ports, gpu_id, tp_rank)
        runner = wrapper.torch_runner
        try:
            assert runner.model_config.context_len == 262144 and runner.max_total_num_tokens >= 262144
            graph = runner.decode_cuda_graph_runner
            assert graph is not None and graph.capture_bs == [1]
            save_json(attempt / "runtime.json", dict(args=args, gpu=uuid, capacity=int(runner.max_total_num_tokens),
                      device=torch.cuda.get_device_name(), sglang=sglang.__version__, torch=torch.__version__,
                      triton=triton.__version__, cuda=torch.version.cuda, one_batch_sha256=digest(bench.__file__),
                      paired_runtime_sha256=digest(paired_file), same_server_args=True))
            save_json(attempt / "qualified.json", qualify(wrapper, tok, graph, attempt))
            print("Qualified FP32 state and CUDA Graph", flush=True)
            records = {}
            paired_scores = []
            for question, seed in protocol["slots"][slot]:
                dest = ROOT / "slots" / slot / "endpoints" / question / str(seed)
                dest.mkdir(parents=True, exist_ok=True)
                if not (dest / "result.json").is_file():
                    print("Formal", question, seed, flush=True)
                    result = produce(wrapper, tok, graph, protocol["cases"][question], seed,
                                     protocol["sampler"], dest, attempt)
                    freeze(dest / "result.json", result)
                subprocess.run([sys.executable, "-B", str(HERE / "score_unit.py"), str(dest)],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"),
                               check=True)
                records[f"{question}/{seed}"] = digest(dest / "score.json")
                other = PARENT / "slots" / slot / "endpoints" / question / str(seed)
                if (other / "score.json").is_file():
                    fp, quant = read(dest / "score.json"), read(other / "score.json")
                    assert quant["result_sha256"] == digest(other / "result.json")
                    assert (quant["question"], quant["seed"]) == (question, seed)
                    assert quant["scorer_sha256"] == fp["scorer_sha256"] and quant["gold_sha256"] == fp["gold_sha256"]
                    assert read(other / "result.json")["gpu"] == uuid
                    paired_scores.append(dict(question=question, seed=seed, fp=fp["correct"],
                                        leapquant=quant["correct"], fp_score_sha256=records[f"{question}/{seed}"],
                                        leapquant_score_sha256=digest(other / "score.json")))
            save_json(ROOT / "slots" / slot / "paired.json",
                      dict(gpu=uuid, planned=len(records), matched=len(paired_scores), rows=paired_scores))
            freeze(ROOT / "slots" / slot / "complete.json", dict(gpu=uuid, arm=ARM, scored=len(records),
                   protocol_sha256=digest(ROOT / "fp_protocol.json"), records=records))
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()

    bench.correctness_test = launch
    bench.main(cfg, bench.BenchArgs(correctness_test=True, batch_size=(1,), input_len=(32,),
                                    output_len=(12,), cut_len=32))


if __name__ == "__main__":
    main()
