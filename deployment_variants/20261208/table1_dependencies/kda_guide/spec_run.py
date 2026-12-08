"""Run the native R128 W16 B and 2K-F arms through the frozen 256K engine."""
from argparse import ArgumentParser
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from archive import BASE, LQ, PROTOCOL, digest, hashes, load, verified_protocol
from ledger import BUDGET, PYTHON, ROOT, SEEDS, table_plan, unit, utc, save, verified_score

MODE = os.environ["TABLE1_KDA_MODE"]
SLOT = os.environ["TABLE1_KDA_SLOT"]
PHASE = os.environ["TABLE1_KDA_PHASE"]
EVIDENCE = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
GPU = os.environ["CUDA_VISIBLE_DEVICES"]
GUIDED = MODE == "native_f2048"
GATE = PHASE == "gate"
DRAFT_SHA = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
TARGET_INDEX = "84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9"
ARCHIVED_BCD = BASE/"leapquant-nextn-bcd-256k-20261204/releases/76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8"


def install():
    import torch
    import hooks
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    if getattr(install, "done", False):
        return
    install.done = True
    hooks.install()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if GUIDED:
        import policies
        policies.install("F", "qual" if GATE else "formal")
        policies.bind()
        rank = policies.STATE.rank

        def selection(reference, queries, cache, locations, history, positions, scale):
            chosen = rank(reference, queries, cache, locations, history, positions, scale)
            if GATE:
                save(EVIDENCE/"guide-events.json", dict(events=policies.STATE.evidence))
            elif (EVIDENCE/"current-unit").is_file():
                dest = Path((EVIDENCE/"current-unit").read_text().strip())
                receipt = dest / "target-query-route.json"
                if not receipt.is_file():
                    save(receipt, dict(history=history, target_layer=23, selected_positions=BUDGET,
                         target_query_position=int(policies.STATE.query_pos.item()),
                         target_cache_is_distinct=policies.STATE.target_cache.data_ptr()!=cache.data_ptr(),
                         logical_indices=True))
            return chosen

        policies.STATE.rank = selection

    original = SamplingBatchInfo.from_schedule_batch.__func__
    seen = set()

    def record_seed(cls, batch, vocab_size):
        info = original(cls, batch, vocab_size)
        for req in batch.reqs:
            seed = req.sampling_params.sampling_seed
            if isinstance(seed, int) and seed not in seen:
                assert info.sampling_seed is not None and info.sampling_seed.numel() == 1
                assert int(info.sampling_seed.item()) == seed
                save(EVIDENCE/f"seed-{seed}.json", dict(seed=seed, device_seed_verified=True))
                seen.add(seed)
        return info

    SamplingBatchInfo.from_schedule_batch = classmethod(record_seed)
    forward_decode = TritonAttnBackend.forward_decode
    target_layers, saved = set(), []

    def observe_rows(backend, q, k, v, layer, batch, *args, **kwargs):
        if not backend.is_draft_runner and batch.forward_mode.is_target_verify():
            assert backend.enable_deterministic and q.shape[0] == 1 and kwargs["save_kv_cache"] is False
            target_layers.add(int(layer.layer_id))
            if GATE and int(layer.layer_id) == 23:
                meta = backend.forward_metadata
                saved.append((torch.cuda.is_current_stream_capturing(),meta.kv_indptr,meta.kv_indices))
                del saved[:-4]
        return forward_decode(backend, q, k, v, layer, batch, *args, **kwargs)

    TritonAttnBackend.forward_decode = observe_rows
    forward = ModelRunner.forward

    def observe_forward(runner, batch, *args, **kwargs):
        value = forward(runner, batch, *args, **kwargs)
        if runner.is_draft_worker or not batch.forward_mode.is_target_verify():
            return value
        if not (EVIDENCE/"target-graph.json").is_file() and (EVIDENCE/"warmed").is_file():
            assert value.can_run_graph and runner.decode_cuda_graph_runner.capture_bs == [1]
            assert target_layers == {3,7,11,15,19,23}
            save(EVIDENCE/"target-graph.json", dict(cuda_graph_replay=True, verified_rows=4,
                 capture_batch=[1], layers=sorted(target_layers)))
        if GATE and (EVIDENCE/"sample").is_file() and (EVIDENCE/"sample").read_text().strip()=="long":
            proof = EVIDENCE / "target-full-history.json"
            if not proof.is_file():
                prefix = int(batch.positions[0].item())
                if prefix > BUDGET:
                    assert value.can_run_graph and len(saved) == 4
                    lengths = [int(ptr[1].item()) for _,ptr,_ in saved]
                    assert lengths == list(range(prefix+1,prefix+5))
                    assert all(capture and ids.untyped_storage().nbytes()//ids.element_size()>=lengths[-1]
                               for capture,_,ids in saved)
                    save(proof, dict(layer=23, full_prefix=prefix, effective_rows=lengths, cuda_graph_replay=True))
        return value

    ModelRunner.forward = observe_forward


def argv_for(ready):
    old = Path((LQ/"slots"/SLOT/"current").read_text().strip())/"runtime.json"
    runtime = load(old)
    assert runtime["gpu"] == GPU
    flags = list(runtime["args"])
    for option, value in (("--mem-fraction-static","0.82"),("--port","33716")):
        flags[flags.index(option)+1] = value
    assert flags[flags.index("--context-length")+1] == flags[flags.index("--max-total-tokens")+1] == "262144"
    assert flags[flags.index("--tp-size")+1] == flags[flags.index("--max-running-requests")+1] == "1"
    assert "--enable-deterministic-inference" in flags and "--disable-radix-cache" in flags
    flags += ["--chunked-prefill-size","-1","--max-prefill-tokens","4096","--stream-interval","64",
              "--speculative-algorithm","NEXTN","--speculative-draft-model-path",ready["draft"],
              "--speculative-num-steps","3","--speculative-eagle-topk","1","--speculative-num-draft-tokens","4",
              "--speculative-accept-threshold-single","1.0","--speculative-accept-threshold-acc","1.0"]
    return flags,digest(old)


def qualify(engine, protocol, generate, capacity):
    sampler = protocol["sampler"]
    short = protocol["cases"]["aime26_01"]
    # Exercise the actual sampling seed tensor for all three seeds.
    for seed in SEEDS:
        generate(engine,short,sampler,seed,24 if GATE else 48,check_budget=True)
        (EVIDENCE/"warmed").touch()
        assert load(EVIDENCE/f"seed-{seed}.json") == dict(seed=seed,device_seed_verified=True)
    physical = load(EVIDENCE/"physical.json")
    bound = load(EVIDENCE/"bound.json")
    graph = load(EVIDENCE/"target-graph.json")
    assert physical["basis"]=="I" and physical["width"]==16 and physical["high_directions"]==0
    assert physical["actual_kernel"]=="kda_window._step_window" and len(physical["layers"])==18
    assert all(row["codes_dtype"]=="torch.int8" and row["scale_dtype"]=="torch.float32"
               and row["staged_depth"]==4 and not row["native_dense"] for row in physical["layers"])
    assert bound["native_dense_bytes"]==0 and bound["stage_slots"]==4 and bound["speculative"]
    assert graph["cuda_graph_replay"] and graph["verified_rows"]==4
    cache = load(EVIDENCE/"draft-cache.json")
    assert {"prefill","decode1","decode2","extend"} <= cache.keys()
    assert all(row["key_dtype"]==row["value_dtype"]=="torch.bfloat16" and row["key_shape"][1:]==[1,576]
               for row in cache.values())
    evidence = {}
    if GATE:
        (EVIDENCE/"sample").write_text("short\n")
        (EVIDENCE/"record").touch()
        try:
            tokens,timing = generate(engine,short,sampler,3,64,check_budget=True)
        finally:
            (EVIDENCE/"record").unlink(missing_ok=True)
        save(EVIDENCE/"short-replay.json", dict(ids=tokens,ids_sha256=hashes(tokens), timing=timing))
        assert load(EVIDENCE/"prefix-branches.json")["next_outputs_and_all_packed_fields_exact"]
        rows = load(EVIDENCE/"rounds.json")["rounds"]
        assert rows and all(1<=r["committed"]<=4 and r["accepted_drafts"]+1==r["committed"] for r in rows)
        if GUIDED:
            full_gate = Path((ROOT/"attempts/native_full.gate.current").read_text().strip())
            assert (full_gate/"exit.code").read_text().strip()=="0"
            full = load(full_gate/"short-replay.json")
            if full["ids"] != tokens:
                location = next(i for i,(a,b) in enumerate(zip(full["ids"],tokens)) if a!=b)
                save(EVIDENCE/"first-short-divergence.json",dict(position=location,full=full["ids"][location],
                      selected=tokens[location]))
                raise RuntimeError(f"Short-history B/F output differs at token {location}")
            assert load(full_gate/"qualified.json")["passed"]
            evidence["short_full_parity"] = True
        (EVIDENCE/"sample").write_text("long\n")
        long = protocol["cases"]["aime26_30"]
        ids, timing = generate(engine,long,sampler,3,BUDGET+320-len(long["ids"]),check_budget=True)
        assert timing["engine_meta"]["spec_verify_ct"] > 0
        proof = load(EVIDENCE/"target-full-history.json")
        assert proof["full_prefix"]>BUDGET and proof["cuda_graph_replay"]
        strict = load(EVIDENCE/"strict-sampling.json")
        assert strict["actual_seed"]==3 and strict["strict_threshold_single"]==strict["strict_threshold_accum"]==1.0
        if GUIDED:
            events = load(EVIDENCE/"guide-events.json")["events"]
            assert len(events)>=2
            assert all(r["target_layer"]==23 and r["target_query_position"]==r["history"]-1
                   and r["target_map_is_distinct_cache"] and r["returned_indices_are_logical"] for r in events)
            first_target = events[0]["history"]
            warm_selection = load(EVIDENCE/"selection-long/refresh-0001.json")
            assert warm_selection["ranking_source"]=="draft_initial"
            evidence["target_refreshes"] = events
        else:
            first_target = BUDGET+1
        evidence["actual_reads"] = {}
        for name in ("decode1","decode2","extend"):
            eligible = []
            for path in EVIDENCE.glob(f"reads-long-{name}*-budget.json"):
                row = load(path)
                if row["history"]>=first_target:
                    eligible.append((path,row))
            assert eligible, name
            path,row = sorted(eligible,key=lambda item:item[1]["history"])[0]
            assert row["physical_ids_verified"] and row["visible_history"]==(BUDGET if GUIDED else row["history"])
            evidence["actual_reads"][name] = dict(history=row["history"],visible=row["visible_history"],
                                                  proof=path.name,sha256=digest(path))
        evidence["target_full_history"] = proof
    save(EVIDENCE/"qualified.json", dict(passed=True, mode=MODE, gpu=GPU, allocated_tokens=capacity,
         physical=physical, verify_graph=graph, seeds=list(SEEDS), **evidence))


def formal(engine,protocol,ready,generate):
    from transformers import AutoTokenizer

    previous = Path((ROOT/"attempts"/f"{MODE}.gate.current").read_text().strip())
    assert (previous/"exit.code").read_text().strip()=="0"
    previous_qual = load(previous/"qualified.json")
    assert previous_qual["passed"] and previous_qual["gpu"] == GPU and previous_qual["mode"]==MODE
    assert load(previous/"manifest.json")["argv"]==load(EVIDENCE/"manifest.json")["argv"]
    tokenizer = AutoTokenizer.from_pretrained(ready["target"], local_files_only=True,trust_remote_code=True)
    records = {}
    for q,seed in table_plan()["slots"][SLOT]["jobs"][MODE]:
        path = unit(MODE,q,seed)
        path.mkdir(parents=True,exist_ok=True)
        if not (path/"result.json").is_file():
            case = protocol["cases"][q]
            identifying = dict(config=MODE,slot=SLOT,question=q,seed=seed,gpu=GPU)
            save(EVIDENCE/"current.json",dict(**identifying, started=utc()))
            if (path/"start.json").exists():
                save(EVIDENCE/f"retry-{q}-{seed}.json",dict(old_start_sha256=digest(path/"start.json"),resumed=utc()))
            save(path/"start.json",dict(**identifying,attempt=str(EVIDENCE),started=utc()))
            (EVIDENCE/"current-unit").write_text(str(path)+"\n")
            print("GENERATING",MODE,q,seed,flush=True)
            try:
                ids,timing = generate(engine,case,protocol["sampler"],seed,case["cap"],path/"progress.json")
                assert load(EVIDENCE/f"seed-{seed}.json")["device_seed_verified"]
                save(path/"result.json",dict(**identifying,protocol_sha256=PROTOCOL,attempt=str(EVIDENCE),
                     manifest_sha256=digest(EVIDENCE/"manifest.json"),qualification_sha256=digest(EVIDENCE/"qualified.json"),
                     prompt_sha256=case["prompt_sha"],output_sha256=hashes(ids),cap=case["cap"],output_ids=ids,
                     raw_text=tokenizer.decode(ids,skip_special_tokens=True),
                     termination="eos" if ids[-1]==protocol["sampler"]["EOS"] else "length",**timing))
            finally:
                (EVIDENCE/"current-unit").unlink(missing_ok=True)
        if not (path/"score.json").is_file():
            subprocess.run([str(PYTHON),"-B",str(ROOT/"source/ledger.py"),"score",SLOT,MODE,q,str(seed)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false"),check=True)
        score = verified_score(path,SLOT,MODE,q,seed,protocol)
        records[f"{q}/{seed}"] = score["score_sha256"]
        (EVIDENCE/"current.json").unlink(missing_ok=True)
        print("SCORED",MODE,q,seed,flush=True)
    assert len(records)==30
    save(EVIDENCE/"complete.json",dict(scored=len(records),records=records,completed_at=utc()))


def main():
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    # The historic, frozen deployment supplies the streamed 256K runner and sampling/termination checks.
    guide = importlib.util.spec_from_file_location("frozen_kda_256k_generate", ARCHIVED_BCD/"formal.py")
    archived = importlib.util.module_from_spec(guide)
    guide.loader.exec_module(archived)
    generate = archived.generate

    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==GPU
    assert GPU==table_plan()["slots"][SLOT]["gpu"]
    assert (sglang.__version__,torch.__version__)==("0.5.19","2.9.1+cu128")
    ready = load(BASE/"ops/models-ready.json")
    assert (ready["slot"],ready["gpu"])==(SLOT,GPU)
    assert digest(Path(ready["draft"])/"model-mtp.safetensors")==ready["draft_sha256"]==DRAFT_SHA
    assert digest(Path(ready["target"])/"model.safetensors.index.json")==TARGET_INDEX
    protocol = verified_protocol()
    assert max(len(row["ids"]) for row in protocol["cases"].values())<=BUDGET
    argv,base = argv_for(ready)
    parser=ArgumentParser()
    ServerArgs.add_cli_args(parser)
    settings=ServerArgs.from_cli_args(parser.parse_args(argv))
    install()
    save(EVIDENCE/"manifest.json",dict(config=MODE,phase=PHASE,slot=SLOT,gpu=GPU,torch=torch.__version__,
         cuda=torch.version.cuda,sglang=sglang.__version__,argv=argv,protocol_sha256=PROTOCOL,
         plan_sha256=digest(ROOT/"plan.json"),source_sha256=digest(ROOT/"SOURCE_SHA256SUMS"),
         archived_runtime_sha256=base,mtp_sha256=DRAFT_SHA,target_index_sha256=TARGET_INDEX,
         target_state="native R128 INT8 W16",draft_history=BUDGET if GUIDED else "full",
         sampling=protocol["sampler"],started=utc()))
    engine = sglang.Engine(server_args=settings)
    try:
        info=engine.get_server_info()
        assert int(info["context_length"])==262144 and int(info["max_total_num_tokens"])>=262144
        qualify(engine,protocol,generate,int(info["max_total_num_tokens"]))
        if not GATE:
            formal(engine,protocol,ready,generate)
    finally:
        engine.shutdown()


if __name__=="__mp_main__":
    install()
elif __name__=="__main__":
    main()
