"""Fixed-cohort Ling SPEED-Bench runner based on the archived streaming entry."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from run_speed import CAP, EOS, dump, generate, load

ARM = os.environ["DIRECT_SPEED_ARM"]
PHASE = os.environ["SPEED_PHASE"]
IS_F = ARM == "DIRECT_F"
IS_DIRECT = ARM != "FP_AR"
OUT = Path(os.environ["STAGE0_SPEC_EVIDENCE"])


def digest_file(path):
    with Path(path).open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def token_hash(ids):
    if sys.byteorder != "little":
        raise RuntimeError("This archive requires little-endian unsigned 32-bit token hashing")
    return sha256(array("I", ids).tobytes()).hexdigest()


def install():
    import torch
    from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
    from sglang.srt.model_executor.model_runner import ModelRunner

    native = {}
    readout = None
    adapter = None
    if IS_DIRECT:
        import spec_adapter as adapter
        import target
        from leap_readout import ReadoutCheckpoint
        readout = ReadoutCheckpoint
        if IS_F:
            target.Checkpoint = ReadoutCheckpoint
            from run_speed import install as install_f
            install_f()
            if PHASE == "qual":
                audit_commits(adapter)
        else:
            import ordinary_target
            from long_prefill import install as install_prefill
            ordinary_target.Checkpoint = ReadoutCheckpoint
            target.LeapLayer = ordinary_target.LeapLayer
            install_prefill(False)
            ordinary_target.LeapLayer = target.LeapLayer
            ordinary_target.install("kda", "leap")
    else:
        packed = KDAKernelDispatcher.packed_decode

        def observed(dispatcher, *args, **kw):
            if not native:
                state = kw["ssm_states"]
                assert state.is_cuda and state.dtype == torch.float32
                assert type(dispatcher.decode_kernel).__name__ == "TritonKDAKernel"
                assert all(v is None for k,v in kw.items() if k.startswith("replayssm"))
                native.update(codec="TritonKDAKernel", state_dtype=str(state.dtype))
            return packed(dispatcher, *args, **kw)

        KDAKernelDispatcher.packed_decode = observed

    forward = ModelRunner.forward
    attested = False

    def prove(runner, batch, *args, **kwargs):
        nonlocal attested
        result = forward(runner, batch, *args, **kwargs)
        checking = batch.forward_mode.is_target_verify() if IS_F else batch.forward_mode.is_decode()
        if runner.is_draft_worker or not checking:
            return result
        assert result.can_run_graph, (ARM, batch.forward_mode)
        if attested:
            return result
        assert batch.batch_size == 1
        assert str(runner.kv_cache_dtype) == "torch.bfloat16"
        proof = dict(arm=ARM, target_graph_replayed=True, attention_kv_dtype=str(runner.kv_cache_dtype),
                     target_attention_backend=runner.server_args.attention_backend, batch_size=1,
                     nextn=IS_F, target_mla_history="full", verify_positions=4 if IS_F else 0)
        if IS_DIRECT:
            layers = adapter.MANAGER.layers
            assert len(layers) == 18
            for layer in layers.values():
                assert type(layer.codec) is readout
                assert layer.codec.window.width == 16 and layer.codec.window.dense is None
                assert tuple(t.dtype for t in layer.codec.fields()) == (
                    torch.int8, torch.float32, torch.float32, torch.float16, torch.float16)
                assert len(layer.candidates) == (4 if IS_F else 0)
                assert all(type(codec) is readout for codec, _ in layer.candidates)
            if IS_F:
                original = load(OUT/"physical.json")
                assert original["graph"] and original["target_split_kv_layers"] == [3,7,11,15,19,23]
            proof.update(codec=readout.__name__, kernel="_direct_step", w16_boundary="archived _dense_step",
                         recurrent_layers=len(layers), speculative_stage_slots=4 if IS_F else 0,
                         target_verify_candidates_bound=bool(IS_F))
        else:
            assert native
            proof.update(native)
        dump(OUT/"route.json",proof)
        attested=True
        return result

    ModelRunner.forward = prove


def audit_commits(adapter):
    """Check actual commits in qualification using the existing accepted-row ABI."""
    import torch
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    original = HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    receipts = []
    seen = set()

    def checked(backend, last_correct_step_indices, *args, **kwargs):
        manager = adapter.MANAGER
        pointer = OUT/"current-unit"
        if manager is None or not pointer.is_file() or backend.linear_attn_backend.req_to_token_pool is not manager.pool:
            return original(backend,last_correct_step_indices,*args,**kwargs)
        index = int(last_correct_step_indices.item())
        assert 0 <= index < 4
        first = next(iter(manager.layers.values()))
        before = int(first.live["clock"].item())
        category = (index, before//16 != (before+index+1)//16)
        if category in seen:
            return original(backend,last_correct_step_indices,*args,**kwargs)
        result = original(backend,last_correct_step_indices,*args,**kwargs)
        assert all(int(layer.live["clock"].item()) == before+index+1 for layer in manager.layers.values())
        assert all(torch.equal(layer.live[key], tensor)
                   for layer in manager.layers.values() for key,tensor in layer.candidates[index][1].items())
        seen.add(category)
        receipts.append(dict(before=before, accepted_drafts=index, committed=index+1,
            after=before+index+1, crossed_w16=category[1], selected_candidate_exact=True))
        dump(OUT/"actual-commits.json",receipts)
        return result

    HybridLinearAttnBackend.update_mamba_state_after_mtp_verify = checked


def main():
    import sglang
    import torch
    import triton
    from transformers import AutoTokenizer
    from sglang.srt.server_args import ServerArgs

    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    args = cli.parse_args()
    fixed = load(args.root/"fixed_prompts.json")
    old = load(args.root/"prior_F_manifest.json")
    assert old["arm"]=="F" and old["phase"]=="formal"
    assert dump and old["sample_ids"]==fixed["ids"]
    assert sglang.__version__==old["sglang"] and torch.__version__==old["torch"]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert torch.cuda.get_device_name() == old["gpu"]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

    argv=list(old["argv"])
    if not IS_F:
        for flag in ("--speculative-algorithm","--speculative-draft-model-path","--speculative-num-steps",
                     "--speculative-eagle-topk","--speculative-num-draft-tokens",
                     "--speculative-accept-threshold-single","--speculative-accept-threshold-acc"):
            i=argv.index(flag)
            del argv[i:i+2]
    elif PHASE=="qual":
        i=argv.index("--log-level")
        argv[i+1]="info"
    model=Path(argv[argv.index("--model-path")+1])
    assert digest_file(model/"model.safetensors.index.json")=="84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9"
    model_files={key:digest_file(model/key) for key in old["model_tokenizer_sha256"]}
    assert model_files==old["model_tokenizer_sha256"]
    if IS_F:
        draft=Path(argv[argv.index("--speculative-draft-model-path")+1])
        assert digest_file(draft/"model-mtp.safetensors")==old["draft_sha256"]
    for name,digest in fixed["prior_storage_sha256"].items():
        assert digest_file(args.root/name)==digest
    rows={row["question_id"]:row for row in map(json.loads,(args.root/"prompts.jsonl").read_text().splitlines())}
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=True)

    def encode(text):
        formatted=tokenizer.apply_chat_template([dict(role="user",content=text)],
            add_generation_prompt=True,enable_thinking=False,tokenize=False)
        return tokenizer(formatted,add_special_tokens=False).input_ids

    prompts={key:encode(rows[key]["turns"][0]) for key in fixed["ids"]}
    for key,ids in prompts.items():
        ref=fixed["input_tokens"][key]
        assert len(ids)==ref["pad"] and token_hash(ids)==ref["sha256"], key
    ids_to_run=fixed["ids"][:1] if PHASE=="qual" else fixed["ids"]
    p=ArgumentParser()
    ServerArgs.add_cli_args(p)
    settings=ServerArgs.from_cli_args(p.parse_args(argv))
    assert settings.disable_radix_cache and settings.tp_size==1
    assert (settings.speculative_algorithm=="NEXTN") == IS_F
    assert not settings.enable_linear_replayssm
    if IS_F:
        assert (settings.speculative_num_steps,settings.speculative_eagle_topk,settings.speculative_num_draft_tokens)==(3,1,4)

    manifest=dict(arm=ARM, phase=PHASE, gpu=old["gpu"], gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
        torch=torch.__version__,sglang=sglang.__version__,triton=triton.__version__,
        cuda=torch.version.cuda,argv=argv,prior_manifest_sha256=digest_file(args.root/"prior_F_manifest.json"),
        f_release_sha256=old["source_sha256"],experiment_git_base=os.environ["DIRECT_GIT_BASE"],
        source_sha256={p.name:digest_file(p) for p in sorted((args.root/"source").glob("*.py"))},
        target_weights_dtype="bfloat16", target_checkpoint_index_sha256=digest_file(model/"model.safetensors.index.json"),
        target_model_tokenizer_sha256=model_files,draft_sha256=old["draft_sha256"] if IS_F else None,
        sample_ids=ids_to_run,all_inputs_verified=fixed["input_tokens"],
        dataset_revision=fixed["revision"],previous_timing_csv_sha256=fixed["old_timing_csv_sha256"],
        timing="stream wall-clock from first arrival to completion, first chunk excluded from token numerator")
    dump(OUT/"manifest.json",manifest)

    counter=None
    if IS_F and PHASE=="formal":
        from counters import Counter
        counter=Counter(OUT,client=True)
    install()
    engine=sglang.Engine(server_args=settings)
    pointer=OUT/"current-unit"

    def select(unit,ids):
        unit.mkdir()
        (unit/"prompt-length.txt").write_text(str(len(ids))+"\n")
        pointer.write_text(str(unit))

    try:
        short=encode("Reply directly with a short list of even numbers.")
        generate(engine,short,32)
        proof=load(OUT/"route.json")
        assert proof["target_graph_replayed"] and proof["nextn"]==IS_F and proof["arm"]==ARM
        (OUT/"warmed").touch()
        if PHASE=="formal":
            warm=encode(rows[fixed["warm_prompt"]]["turns"][0])
            select(OUT/"priming",warm)
            primed,_,_,_,_=generate(engine,warm,256)
            pointer.unlink()
            dump(OUT/"priming"/"settings.json",dict(id=fixed["warm_prompt"],input_sha256=token_hash(warm),
                  output_tokens=len(primed),counted=False))
        for key in ids_to_run:
            ids=prompts[key]
            unit=OUT/key
            select(unit,ids)
            (OUT/"sample").write_text(key)
            print(f"START {ARM} {key} {len(ids)} input tokens",flush=True)
            tokens,meta,ttft,first,elapsed=generate(engine,ids,256 if PHASE=="qual" else CAP)
            rounds=int(meta.get("spec_verify_ct") or 0)
            accepted=int(meta.get("spec_accepted_drafts") or 0)
            proposed=int(meta.get("spec_proposed_drafts") or 0)
            if IS_F:
                assert rounds>0 and proposed==3*rounds and accepted<=proposed
            else:
                assert rounds==accepted==proposed==0
            result=dict(arm=ARM,id=key,input_sha256_uint32le=token_hash(ids),prompt_tokens=len(ids),
                output_ids=tokens,output_sha256_uint32le=token_hash(tokens),completion_tokens=len(tokens),
                first_chunk_tokens=first,finish=meta["finish_reason"],ttft_seconds=ttft,
                end_to_end_seconds=elapsed,decode_seconds=elapsed-ttft,
                decode_tok_s=(len(tokens)-first)/(elapsed-ttft),rounds=rounds,
                accepted_tokens=accepted,accepted_per_round=accepted/rounds if IS_F else None,
                commit_per_round=meta["spec_accept_length"] if IS_F else None,proposed_tokens=proposed,
                cached_prompt_tokens=meta.get("cached_tokens",0))
            if counter:
                rf=counter.snapshot(unit)
                assert rf["initial"]==1
                result.update(initial_refreshes=rf["initial"],decode_refreshes=rf["decode"],refresh_events=rf["events"])
            elif not IS_F:
                result.update(initial_refreshes=0,decode_refreshes=0,refresh_events=[])
            dump(unit/"result.json",result)
            pointer.unlink()
            print(f"DONE {ARM} {key} {len(tokens)} output tokens",flush=True)
        if IS_F and PHASE=="qual":
            generate(engine,short,16)
            built_in=load(OUT/"prefix-branches.json")
            assert built_in["accepted_input_lengths"]==[1,2,3,4] and built_in["next_outputs_and_all_packed_fields_exact"]
            checks=load(OUT/"actual-commits.json")
            assert any(c["accepted_drafts"]<3 for c in checks) and any(c["crossed_w16"] for c in checks)
            unit=OUT/ids_to_run[0]
            rf=load(unit/"refresh.json")
            assert rf["initial"]==1
            rows=load(unit/"read-ruler-prefill-last.json")
            assert len(rows["positions"])==4096
            dump(OUT/"gate.json",dict(route=proof,branch_test=built_in,accepted_commit_checks=checks,
                 refreshes=rf["decode"],verified_draft_prefill_positions=len(rows["positions"])))
    finally:
        engine.shutdown()


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()

