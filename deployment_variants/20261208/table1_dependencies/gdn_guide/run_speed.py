"""Measure natural greedy requests with the existing SPEED-Bench streaming clock."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import subprocess
import time

import benchmark

source = Path(__file__).resolve().parent
sys.path.insert(0, str(source))
sys.path.insert(0, os.environ["INDEXED_KERNELS"])

from budget import BUDGET, DYNAMIC, POLICY, RECENT, REMOTE
from counters import Counter

OUT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
PHASE = os.environ["SPEED_PHASE"]
CAP = 1024
RUNTIME_CODE = ("budget.py", "counters.py", "direct_kv.py", "draft.py", "long_prefill.py",
                "prepare_kernels.py", "ranking.py", "run_speed.py", "target_guide.py")


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    benchmark.write(path, obj)


def install():
    import torch
    from draft import span
    from long_prefill import install as install_long

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    install_long(span)
    benchmark.install()


def generate(engine, ids, eos, cap):
    started = time.perf_counter()
    first = None
    last = None
    for item in engine.generate(input_ids=ids, stream=True, sampling_params=dict(
            temperature=0, top_k=1, top_p=1.0, sampling_seed=1, frequency_penalty=0,
            presence_penalty=0, repetition_penalty=1, stop_token_ids=eos, ignore_eos=False,
            no_stop_trim=True, max_new_tokens=cap)):
        now = time.perf_counter()
        if first is None and item["meta_info"]["completion_tokens"]:
            first = now, item["meta_info"]["completion_tokens"]
        last = item
    ended = time.perf_counter()
    assert first is not None and last is not None
    out = last["output_ids"]
    meta = last["meta_info"]
    assert meta["prompt_tokens"] == len(ids) and len(out) == meta["completion_tokens"]
    assert meta.get("cached_tokens", 0) == 0 and meta.get("num_retractions", 0) == 0
    assert 1 <= len(out) <= cap
    finish = meta["finish_reason"]
    assert finish["type"] in ("stop", "length"), finish
    assert finish["type"] != "length" or len(out) == cap
    return out, meta, first[0] - started, first[1], ended - started


def request_receipts():
    physical = load(OUT / "physical.json")
    assert physical["graph"] and physical["window"] == 16 and physical["leapquant_rank"] == 4
    assert physical["basis"] == "native" and not physical["dense_state"]
    assert physical["speculative_stage_slots"] == 4 and len(physical["layers"]) == 24
    binding = load(OUT / "bound.json")
    assert binding["native_dense_bytes"] == 0 and binding["stage_slots"] == 4
    attention = load(OUT / "target-attention.json")
    assert attention["cuda_graph"] and attention["layers"] == list(range(3, 32, 4))
    mtp = load(OUT / "mtp-weights.json")
    assert mtp["model"] == "Qwen3_5ForCausalLMMTP" and mtp["shared_embedding"] and mtp["shared_lm_head"]
    return dict(graph=True, recurrent_layer_count=24, target_attention_layers=attention["layers"])


def main():
    import sglang
    import torch
    from gdn_speed_fixture import official
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer

    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    root = args.root
    dataset = load(root / "dataset.json")
    inputs = load(root / "input_manifest.json")
    cases = load(args.plan)
    assert len(cases) == len(set(cases)) and set(cases) <= set(dataset["initial"])
    assert sys.byteorder == "little" and array("I").itemsize == 4
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4090"
    argv = benchmark.flags()
    changes = {"--context-length": "49152", "--max-total-tokens": "49152",
               "--chunked-prefill-size": "8192", "--max-prefill-tokens": "8192",
               "--stream-interval": "1", "--port": "32972"}
    for flag, value in changes.items():
        argv[argv.index(flag) + 1] = value
    if PHASE == "formal":
        argv += ["--decode-log-interval", "10000000", "--log-level", "warning"]
    server_parser = ArgumentParser()
    ServerArgs.add_cli_args(server_parser)
    server = ServerArgs.from_cli_args(server_parser.parse_args(argv))
    assert server.tp_size == server.max_running_requests == 1 and server.disable_radix_cache
    assert not server.disable_cuda_graph and not server.enable_deterministic_inference
    assert server.speculative_algorithm == "NEXTN" and server.speculative_num_steps == 3
    assert server.speculative_eagle_topk == 1 and server.speculative_num_draft_tokens == 4
    assert server.speculative_accept_threshold_single == server.speculative_accept_threshold_acc == 1.0
    model = Path(server.model_path)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    eos = sorted(official().stop_ids(tokenizer))
    conf = load(model / "config.json")
    generation = model / "generation_config.json"
    stop_config = (load(generation)["eos_token_id"] if generation.is_file()
                   else conf.get("text_config", conf)["eos_token_id"])
    assert set([stop_config] if isinstance(stop_config, int) else stop_config) <= set(eos)
    from target import LeapLayer
    from leap_codec import Checkpoint
    from inspect import getfile
    frozen = Path(getfile(LeapLayer)).parent
    assert Path(getfile(Checkpoint)).parent == frozen == benchmark.ROOT
    import draft
    import direct_kv
    import gdn_indexed_decode
    import gdn_indexed_extend
    indexed = Path(os.environ["INDEXED_KERNELS"])
    assert Path(draft.__file__).parent == Path(direct_kv.__file__).parent == source
    assert Path(gdn_indexed_decode.__file__).parent == Path(gdn_indexed_extend.__file__).parent == indexed
    sglang_git = Path(sglang.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(sglang_git), "rev-parse", "HEAD"],
                                       text=True).strip()
    driver = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                      "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    write(OUT / "manifest.json", dict(budget=BUDGET, policy=POLICY, phase=PHASE, argv=argv, cases=cases,
          gpu=torch.cuda.get_device_name(), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], cuda=torch.version.cuda,
          torch=torch.__version__, sglang=sglang.__version__, sglang_git=revision, driver=driver,
          decode_backend="triton", verify_graph="full", draft_graph="full", deterministic=False,
          stream_interval=1, no_prefix_cache=True, context=server.context_length, prefill_chunk=8192,
          dense_draft_prefill=True,
          history_per_head=BUDGET, recent=RECENT if DYNAMIC else BUDGET, remote=REMOTE if DYNAMIC else 0,
          sampling=dict(temperature=0, top_k=1, top_p=1, seed=1, cap=CAP, eos=eos, thinking=False),
          model_metadata={p.name: benchmark.digest(p) for p in model.iterdir() if p.name in (
              "config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
              "tokenizer_config.json", "chat_template.jinja")},
          sources={str(p.relative_to(root)): benchmark.digest(p) for p in
                   (*(source / name for name in RUNTIME_CODE), *sorted(indexed.glob("*.py")), root / "job.sh")},
          deployed={p.name:benchmark.digest(p) for p in frozen.glob("*.py")}))
    counter = Counter(OUT, client=True)
    pointer = OUT / "current-unit"

    def ids_for(case):
        receipt = inputs[case]
        raw = (root / "tokens" / f"{case}.u32").read_bytes()
        assert len(raw) == 4 * receipt["prompt_tokens"]
        assert sha256(raw).hexdigest() == receipt["input_sha256_uint32le"]
        return list(array("I",raw))

    def prepare(folder, ids):
        folder.mkdir()
        (folder / "prompt-length.txt").write_text(str(len(ids)) + "\n")
        pointer.write_text(str(folder))

    install()
    engine = sglang.Engine(server_args=server)
    try:
        info = engine.get_server_info()
        assert info["max_total_num_tokens"] >= max(x["prompt_tokens"] for x in inputs.values()) + CAP + 4
        warm = tokenizer.apply_chat_template([dict(role="user", content="Reply directly with a short list of even numbers.")],
                                             add_generation_prompt=True, enable_thinking=False, tokenize=False)
        warm_ids = tokenizer(warm, add_special_tokens=False).input_ids
        short = generate(engine, warm_ids, eos, 32)
        (OUT / "warmed").touch()
        priming = ids_for(dataset["warm_prompt"])
        prepare(OUT / "priming", priming)
        long = generate(engine, priming, eos, 256)
        pointer.unlink()
        write(OUT / "warmup.json", dict(short=dict(input=len(warm_ids), actual_output=len(short[0]), cap=32),
              long=dict(id=dataset["warm_prompt"], input=len(priming), actual_output=len(long[0]), cap=256),
              excluded=True))
        for case in cases:
            case_folder = OUT / case
            ids = ids_for(case)
            prepare(case_folder, ids)
            print(f"START {POLICY}{BUDGET} {case}", flush=True)
            try:
                cap = CAP if PHASE == "formal" else 384
                out, meta, ttft, first, elapsed = generate(engine, ids, eos, cap)
                rounds = int(meta["spec_verify_ct"])
                accepted = int(meta["spec_accepted_drafts"])
                proposed = int(meta["spec_proposed_drafts"])
                assert 0 <= accepted <= proposed and proposed == rounds * 3
                identity = request_receipts()
                events = counter.snapshot(case_folder)
                if DYNAMIC:
                    assert events["initial"] == 1 and events["events"][0]["history"] == len(ids)
                else:
                    assert events["initial"] == events["decode"] == 0
                assert elapsed > ttft
                row = dict(**inputs[case], id=case, budget=BUDGET, policy=POLICY, phase=PHASE,
                           output_ids=out, output_sha256_uint32le=sha256(array("I",out).tobytes()).hexdigest(),
                           completion_tokens=len(out), max_new_tokens=cap, finish=meta["finish_reason"],
                           ttft_seconds=ttft, first_chunk_tokens=first, end_to_end_seconds=elapsed,
                           decode_seconds=elapsed-ttft, decode_tok_s=(len(out)-first)/(elapsed-ttft),
                           rounds=rounds, proposed_tokens=proposed, accepted_tokens=accepted,
                           accepted_per_round=accepted/rounds if rounds else None,
                           commit_per_round=meta.get("spec_accept_length"), refresh=events, **identity)
                write(case_folder / "result.json", row)
                print(f"DONE {POLICY}{BUDGET} {case} {len(out)} tokens {row['decode_tok_s']:.3f} tok/s "
                      f"refresh={events['decode']}", flush=True)
            except Exception as exc:
                write(case_folder / "failure.json", dict(id=case, error=repr(exc)))
                raise
            finally:
                pointer.unlink(missing_ok=True)
        write(OUT / "complete.json", dict(requests=cases, phase=PHASE, budget=BUDGET, policy=POLICY))
    finally:
        engine.shutdown()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
