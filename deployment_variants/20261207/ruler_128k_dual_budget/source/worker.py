"""Run one model, history budget and policy scope with one SGLang engine."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import time

from common import (BUDGETS, CAP, CAPACITY, CORE, MODELS, POLICIES, ROOT, case_path,
                    conformance_rounds, dataset, hash_file, input_ids, load,
                    save, seal_score, token_hash, validate)

MODEL = os.environ["RULER_MODEL"]
ADAPTER = importlib.import_module(f"{MODEL}.adapter")


def now():
    return datetime.now(timezone.utc).isoformat()


def generate(engine, ids, eos, cap):
    options = dict(CORE, max_new_tokens=cap, stop_token_ids=list(eos))
    begin = time.monotonic()
    first = last = None
    for item in engine.generate(input_ids=ids, sampling_params=options, stream=True):
        at = time.monotonic()
        tokens = int(item["meta_info"]["completion_tokens"])
        if tokens and first is None:
            first = (at - begin, tokens)
        last = item
    elapsed = time.monotonic() - begin
    assert first is not None and last is not None
    ids_out = list(last["output_ids"])
    meta = last["meta_info"]
    assert int(meta["prompt_tokens"]) == len(ids) and int(meta["num_retractions"]) == 0
    assert meta.get("cached_tokens") in (None, 0)
    assert len(ids_out) == int(meta["completion_tokens"]) and 1 <= len(ids_out) <= cap
    finish = meta["finish_reason"]
    assert finish["type"] == "stop" and ids_out[-1] in eos or finish["type"] == "length" and len(ids_out) == cap, finish
    assert not (set(eos) & set(ids_out[:-1]))
    return ids_out, meta, first, elapsed


def main():
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    from transformers import AutoTokenizer

    parser = ArgumentParser()
    parser.add_argument("phase", choices=("audit", "formal"))
    parser.add_argument("block", type=int)
    opts = parser.parse_args()
    phase = opts.phase
    assert MODEL in MODELS and phase == os.environ["RULER_PHASE"]
    policy = os.environ["DRAFT_KV_POLICY"]
    budget = int(os.environ["DRAFT_KV_BUDGET"])
    evidence = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    cfg = load(ROOT / "config.json")
    device = cfg["models"][MODEL]
    cuda = os.environ["CUDA_VISIBLE_DEVICES"]
    assert cuda == device["uuid"] and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability(0) == (8, 9)
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert f"GPU-{actual_uuid}" == cuda
    assert budget in BUDGETS and policy in POLICIES
    argv = ADAPTER.server_args()
    argp = ArgumentParser()
    ServerArgs.add_cli_args(argp)
    server = ServerArgs.from_cli_args(argp.parse_args(argv))
    assert server.tp_size == 1 and server.max_running_requests == 1
    assert server.speculative_algorithm == "NEXTN" and server.speculative_num_steps == 3
    assert server.speculative_eagle_topk == 1 and server.speculative_num_draft_tokens == 4
    assert server.speculative_accept_threshold_single == server.speculative_accept_threshold_acc == 1.0
    assert server.context_length >= CAPACITY and server.disable_radix_cache
    assert server.stream_interval == 1
    eos = tuple(ADAPTER.eos())
    assert set(eos) == set(device["eos"])
    directory, data, cases = dataset(MODEL)
    protocol = hash_file(ROOT / "protocol.json")
    frozen = load(ROOT / "protocol.json")
    assert hash_file(directory / "manifest.json") == frozen["inputs"][MODEL]
    if phase == "audit":
        selected = [("ruler-000", directory, cases["ruler-000"], CAP)]
        if budget == 2048:
            audit_data = ROOT / "inputs" / "refresh" / MODEL
            refresh_case = load(audit_data / "case.json")
            selected.append((refresh_case["id"], audit_data, refresh_case, 384))
    else:
        group = cfg["schedule"]["cases_per_block"]
        order = list(cases.values())[opts.block * group:(opts.block + 1) * group]
        assert len(order) == group
        selected = []
        for case in order:
            ident = case["id"]
            path = case_path(MODEL, budget, policy, ident) / "result.json"
            try:
                validate(path, MODEL, budget, policy, case, protocol, cuda)
            except (OSError, KeyError, ValueError, AssertionError, TypeError):
                selected.append((ident, directory, case, CAP))
        if not selected:
            save(evidence / "complete.json", dict(scope=phase, block=opts.block, verified_from_disk=len(order)))
            return
    counter = ADAPTER.client_counter(evidence)
    ADAPTER.install()
    tokenizer = AutoTokenizer.from_pretrained(server.model_path, local_files_only=True, trust_remote_code=True)
    manifest = dict(model=MODEL, policy=policy, budget=budget, phase=phase, block=opts.block, gpu_uuid=cuda,
                    gpu_name=torch.cuda.get_device_name(), started=now(), argv=argv, protocol_sha256=protocol,
                    torch=str(torch.__version__), sglang=sglang.__version__, cuda=torch.version.cuda,
                    source={p.name:hash_file(p) for p in sorted(Path(ADAPTER.__file__).parent.glob("*.py"))},
                    inputs=[dict(id=i, sha256=c["prompt_sha256_uint32le"], cap=cap) for i,_,c,cap in selected],
                    model_fingerprints={name:hash_file(Path(server.model_path) / name)
                                        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")
                                        if (Path(server.model_path) / name).is_file()})
    save(evidence / "manifest.json", manifest)
    engine = sglang.Engine(server_args=server)
    certified = {}
    pointer = evidence / "current-unit"
    marker = evidence / "sample"
    try:
        warm_input = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write the numbers from one to ten, separated by commas."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        warm = tokenizer(warm_input, add_special_tokens=False).input_ids
        (evidence / "warmed").touch()
        generate(engine, warm, eos, 24)
        info = engine.get_server_info()
        assert info["context_length"] >= CAPACITY and info["max_total_num_tokens"] >= CAPACITY, (
            info["context_length"], info["max_total_num_tokens"])
        verified = ADAPTER.verify_engine(engine, evidence)
        save(evidence / "verified.json", dict(adapter=verified, context_length=info["context_length"],
                                               actual_pool=info["max_total_num_tokens"]))
        for ident, home, case, cap in selected:
            current = evidence / "requests" / ident
            current.mkdir(parents=True)
            ids = input_ids(home, case)
            if ident.startswith("ruler-"):
                suffix = tokenizer.decode(ids[-96:], skip_special_tokens=False)
                assert suffix.endswith(case["answer_prefix"]), repr(suffix[-180:])
            (current / "prompt-length.txt").write_text(str(len(ids)) + "\n")
            counter.reset(current)
            if phase == "audit":
                marker.write_text(ident + "\n")
            pointer.write_text(str(current) + "\n")
            print(f"START {MODEL} {policy}{budget} {phase} {ident} prompt={len(ids)}", flush=True)
            try:
                tokens, meta, (ttft, first_count), elapsed = generate(engine, ids, eos, cap)
                rounds = int(meta["spec_verify_ct"])
                proposed = int(meta["spec_proposed_drafts"])
                accepted = int(meta["spec_accepted_drafts"])
                assert rounds > 0 and proposed == 3 * rounds and 0 <= accepted <= proposed
                refresh = ADAPTER.request_receipt(counter, current, rounds)
                assert refresh["initial"] == 1, refresh
                count = len(tokens)
                low, high = conformance_rounds(refresh["events"], rounds, len(ids), count)
                after = refresh.get("rounds_after_refresh")
                if after is not None:
                    assert 0 <= after <= rounds
                    low = high = after
                if not refresh["decode"]:
                    assert low == high == 0
                answer = tokenizer.decode(tokens, skip_special_tokens=True)
                raw_answer = tokenizer.decode(tokens, skip_special_tokens=False)
                if ident.startswith("ruler-"):
                    assert "<think>" not in raw_answer and "</think>" not in raw_answer, raw_answer[:80]
                row = dict(model=MODEL, policy=policy, budget=budget, id=ident, origin="new",
                           protocol_sha256=protocol, gpu_uuid=cuda, gpu_name=manifest["gpu_name"],
                           attempt=str(evidence.relative_to(ROOT)), block=opts.block,
                           prompt_tokens=len(ids), prompt_sha256=case["prompt_sha256_uint32le"],
                           output_tokens=count, output_sha256=token_hash(tokens), output_ids=tokens, answer=answer,
                           stop_reason=meta["finish_reason"]["type"], finish=meta["finish_reason"],
                           ttft_seconds=ttft, elapsed_seconds=elapsed, first_chunk_tokens=first_count,
                           decode_tok_s=(count-first_count)/(elapsed-ttft) if count > first_count and elapsed > ttft else None,
                           proposed=proposed, accepted=accepted, rounds=rounds, committed_in_decode=count-1,
                           commit_per_round=(count-1)/rounds, engine_accept_length=meta.get("spec_accept_length"),
                           refresh=refresh, post_refresh_rounds_min=low, post_refresh_rounds_max=high,
                           attempt_manifest_sha256=hash_file(evidence / "manifest.json"),
                           verified_sha256=hash_file(evidence / "verified.json"))
                if ident.startswith("ruler-"):
                    row["score"] = seal_score(answer, case["outputs"])
                if phase == "audit":
                    row["audit"] = ADAPTER.audit_request(current, len(ids), ident)
                    assert ident.startswith("ruler-") or refresh["decode"] > 0 and low > 0, refresh
                    path = current / "result.json"
                else:
                    path = case_path(MODEL, budget, policy, ident) / "result.json"
                    if path.is_file():
                        target = current / "superseded-invalid.json"
                        target.write_bytes(path.read_bytes())
                save(path, row)
                if phase == "formal":
                    validate(path, MODEL, budget, policy, case, protocol, cuda)
                certified[ident] = hash_file(path)
                print(f"DONE {MODEL} {policy}{budget} {ident} {elapsed:.3f}s output={count} refresh={refresh['decode']}", flush=True)
            except Exception:
                import traceback
                (current / "failure.txt").write_text(traceback.format_exc())
                raise
            finally:
                pointer.unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
        save(evidence / "complete.json", dict(scope=phase, block=opts.block, cases=certified, finished=now()))
    finally:
        engine.shutdown()


if __name__ == "__mp_main__":
    ADAPTER.install()
elif __name__ == "__main__":
    main()
