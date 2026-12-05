"""Run verified Ling C/D through the original SGLang Engine API."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import os
import sys
import time


POINTER = Path(os.environ["STAGE0_SPEC_EVIDENCE"]) / "current-unit"
TRACE = os.environ["RULER_PHASE"] == "audit"
ARM = os.environ["RIFT_ARM"]
BLOCK = 4096
CAP = 128
EXPECTED_DRAFT = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"


def install():
    from long_prefill import install as install_long
    from target import install as install_target
    install_long(TRACE)
    install_target()


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def gen(engine, ids):
    start = time.monotonic()
    first = None
    first_count = None
    last = None
    for item in engine.generate(input_ids=ids, stream=True, sampling_params=dict(
        temperature=0, top_k=1, top_p=1.0, max_new_tokens=CAP,
        stop_token_ids=[156895], ignore_eos=False, no_stop_trim=True, sampling_seed=1)):
        now = time.monotonic()
        if first is None and item["meta_info"]["completion_tokens"]:
            first = now
            first_count = item["meta_info"]["completion_tokens"]
        last = item
    end = time.monotonic()
    assert first is not None and last
    meta = last["meta_info"]
    assert meta["prompt_tokens"] == len(ids) and meta["num_retractions"] == 0
    tokens = last["output_ids"]
    assert len(tokens) == meta["completion_tokens"] and 1 <= len(tokens) <= CAP
    reason = meta["finish_reason"]["type"]
    assert reason == "length" and len(tokens)==CAP or reason == "stop" and tokens[-1]==156895
    return tokens, meta, first-start, end-start, first_count


def main():
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    from study import save_json
    from transformers import AutoTokenizer

    parser = ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--shard", type=int, required=True, choices=(0,1))
    parser.add_argument("--pilot", type=Path)
    a = parser.parse_args()
    original = load(a.manifest)
    assert len(original["plans"]) == 60 and original["draft_sha256"] == EXPECTED_DRAFT
    assert original["source_sha256"] == "76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8"
    assert sglang.__version__ == original["sglang"] and torch.__version__ == original["torch"]
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8,9)
    assert original["gpu"] == os.environ["CUDA_VISIBLE_DEVICES"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = list(original["argv"])
    args[args.index("--max-prefill-tokens")+1] = str(8192)
    args[args.index("--chunked-prefill-size")+1] = str(8192)
    args[args.index("--stream-interval")+1] = "1"
    args[args.index("--port")+1] = "32975"
    # This lets the original free-token count and first streamed token be observed.
    # Target and draft both keep the AIME attempt's quantizer and decode settings.
    assert "--disable-radix-cache" in args
    draft = Path(args[args.index("--speculative-draft-model-path")+1])
    model = Path(args[args.index("--model-path")+1])
    assert digest(draft/"model-mtp.safetensors") == EXPECTED_DRAFT
    draft_config = load(draft/"config.json")
    assert draft_config["num_nextn_predict_layers"] == 1 and not draft_config["mtp_use_kda"]
    settings = ArgumentParser()
    ServerArgs.add_cli_args(settings)
    config = ServerArgs.from_cli_args(settings.parse_args(args))
    a.results.mkdir(parents=True,exist_ok=True)
    evidence = POINTER.parent
    dataset = load(a.pilot if a.pilot else a.dataset/"manifest.json")
    jobs = [c for c in dataset["cases"] if c["index"] % 2 == a.shard and
            (not TRACE or c["index"] < 3)]
    jobs = [c for c in jobs if not (a.results/c["id"]/"result.json").is_file()]
    if not jobs:
        return
    for k,v in dataset["tokenizer_sha256"].items():
        assert digest(model/k) == v,k
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=True)
    save_json(evidence/"launch.json",dict(argv=args,phase=os.environ["RULER_PHASE"],
              arm=ARM,hardware=torch.cuda.get_device_name(),gpu=original["gpu"],
              prior_source_sha256=original["source_sha256"],draft_sha256=EXPECTED_DRAFT,
              data_source=dataset["upstream_commit"], data_seed=dataset["data_seed"],
              sample_ids=[j["id"] for j in jobs]))
    install()
    engine = sglang.Engine(server_args=config)
    try:
        warm_text = tokenizer.apply_chat_template([dict(role="user",content="Reply directly with the number 7.")],
                                                  add_generation_prompt=True,enable_thinking=False,tokenize=False)
        warm = tokenizer(warm_text, add_special_tokens=False).input_ids
        assert type(warm) is list and type(warm[0]) is int
        list(engine.generate(input_ids=warm, stream=True,
             sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True)))
        (evidence/"warmed").touch()
        for case in jobs:
            path = a.results/case["id"]
            path.mkdir(exist_ok=True)
            raw = (a.dataset/f'{case["id"]}.u32').read_bytes()
            assert sha256(raw).hexdigest() == case["prompt_sha256_uint32le"]
            ids = array("I", raw)
            assert sys.byteorder == "little" and len(ids) == case["length"]
            assert 130928 <= len(ids) <= 130944
            assert tokenizer.decode(ids[-48:],skip_special_tokens=False).endswith(case["answer_prefix"])
            (path/"prompt-length.txt").write_text(str(len(ids))+"\n")
            POINTER.write_text(str(path))
            if TRACE:
                (evidence/"sample").write_text(case["id"]+"\n")
            print(f"START {ARM} {case['id']} prefill {len(ids)}",flush=True)
            tokens, meta, ttft, elapsed, first_count = gen(engine, list(ids))
            ans = tokenizer.decode(tokens,skip_special_tokens=True)
            full = tokenizer.decode(tokens,skip_special_tokens=False)
            rounds = meta["spec_verify_ct"]
            accepted = meta["spec_accepted_drafts"]
            assert rounds>0 and meta["spec_proposed_drafts"] == rounds*3
            prefill_reads = path/"read-ruler-prefill-last.json"
            first_refresh = path/"refresh-0001.json"
            if TRACE:
                assert prefill_reads.is_file() and (path/"read-decode1.json").is_file()
                assert (path/"verification-rounds.jsonl").is_file()
            assert first_refresh.is_file() == (ARM == "D")
            physical = load(evidence/"physical.json")
            assert physical["graph"] and physical["window"] == 16 and physical["recurrent_layers"] == 18
            assert "<think>" not in full and "</think>" not in full
            save_json(path/"result.json",dict(arm=ARM, phase=os.environ["RULER_PHASE"],
                     gpu=original["gpu"],id=case["id"],prompt_sha256_uint32le=case["prompt_sha256_uint32le"],
                     prompt_tokens=len(ids),output_ids=tokens,answer=ans,output_with_special=full,
                     finish=meta["finish_reason"],ttft_seconds=ttft,total_seconds=elapsed,decode_seconds=elapsed-ttft,
                     first_chunk_tokens=first_count,decode_tok_s=(len(tokens)-first_count)/(elapsed-ttft),
                     mean_tokens_per_round=meta["spec_accept_length"],
                     rounds=rounds,accepted_drafts=accepted,proposed_drafts=meta["spec_proposed_drafts"],
                     cached_prompt_tokens=meta.get("cached_tokens"),physical=physical,
                     first_refresh_sha256=digest(first_refresh) if first_refresh.is_file() else None,
                     first_read_sha256=digest(prefill_reads) if prefill_reads.is_file() else None))
            POINTER.unlink()
            print(f"DONE {ARM} {case['id']} {elapsed:.3f}s prefill={ttft:.3f}s {len(tokens)} tokens",flush=True)
    finally:
        engine.shutdown()


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
