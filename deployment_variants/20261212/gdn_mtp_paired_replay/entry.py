"""Run replay qualification or the frozen paired cohort on one SM89 GPU."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os
import time

from prepare import CAP, DATASETS, file_hash, ids_hash, read
import runner


def install():
    import replay

    runner.install()
    replay.install(read(Path(os.environ["PAIRED_PLAN"])),Path(os.environ["PAIRED_OUTPUT"]),
                   os.environ["PAIRED_PHASE"] == "qual")


def generate(engine, key, inputs, cap):
    params = dict(temperature=0,top_k=1,top_p=1.0,sampling_seed=1,max_new_tokens=cap,
                  ignore_eos=False,no_stop_trim=True)
    started = time.perf_counter()
    for packet in engine.generate(input_ids=inputs,sampling_params=params,rid=key,stream=True):
        pass
    elapsed = time.perf_counter()-started
    meta = packet["meta_info"]
    assert meta["prompt_tokens"] == len(inputs) and meta["id"] == key
    assert meta.get("cached_tokens",0) == meta.get("num_retractions",0) == 0
    tokens = packet["output_ids"]
    assert meta["completion_tokens"] == len(tokens)
    return tokens,meta,elapsed


def main(args):
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    for child in ("prefixes","receipts"):
        (output/child).mkdir(exist_ok=True)
    plan_path = root/"plan.json"
    plan = read(plan_path)
    freeze = {name: read(root/"inputs"/f"{name}.json") for name in DATASETS}
    for d in DATASETS:
        assert file_hash(root/"inputs"/f"{d}.json") == plan["input_files"][d]
    cases = [c for data in freeze.values() for c in data["cases"]+data["warm"]]
    assert all(ids_hash(c["input_ids"]) == c["input_sha256_uint32le"] for c in cases)
    manifest = plan["archived_manifest"]
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8,9)
    assert props.name == manifest["gpu"] == "NVIDIA GeForce RTX 4090"
    assert "GPU-"+str(props.uuid).removeprefix("GPU-") == manifest["gpu_uuid"]
    assert manifest["circular_slots"] == 16 and manifest["k"] == 3
    flags = SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=33792,phase="speed")
    context = max(c["prompt_tokens"] for c in cases)+CAP+64
    argv = runner.flags(flags,root/"models/Qwen3.5-9B",context,context+32,4096)
    # Allocate shared scratch for the widest graph; the canonical lane switches
    # back to its native k=3 graph before the first real request.
    argv[argv.index("--speculative-num-steps")+1] = "7"
    argv[argv.index("--speculative-num-draft-tokens")+1] = "8"
    assert argv[argv.index("--linear-replayssm-cache-len")+1] == "16"
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = ServerArgs.from_cli_args(parser.parse_args(argv))
    os.environ.update(MOTIVATION_CONFIG=flags.config,PAIRED_PHASE=args.phase,
                      PAIRED_PLAN=str(plan_path),PAIRED_OUTPUT=str(output))
    previous = read(output/"manifest.json") if (output/"manifest.json").exists() else None
    manifest = dict(
        gpu=props.name,gpu_uuid=manifest["gpu_uuid"],checkpoint=manifest["model"],argv=argv,
        sglang=sglang.__version__,torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__,
        engine=str(Path(sglang.__file__).resolve()),plan_sha256=file_hash(plan_path),
        phase=args.phase,canonical_k=3,reference_k=7,testing_depths=plan["draft_depths"],
        repeats=plan["repeats"],ring_slots=16,
        wall="CPU monotonic, synchronized boundaries around native NEXTN worker forward",
        excluded="prefix generation and restore, runtime-state swaps, scheduler relay/output transport, audit, warmup",
    )
    if previous is not None:
        assert previous == manifest, "resume manifest changed"
    else:
        runner.write(output/"manifest.json",manifest)
    all_prompts = plan["prompts"]
    selected = ([min((p for p in all_prompts if p["group"]==d),key=lambda p:p["archived_output_tokens"])
                 for d in DATASETS] if args.phase == "qual" else all_prompts)
    pending = [p for p in selected if not (output/"receipts"/f"{p['key']}.json").is_file()]
    if pending:
        install()
        engine = sglang.Engine(server_args=parsed)
        try:
            info = engine.get_server_info()
            internal, = info["internal_states"]
            physical = internal["motivation"]
            assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
            assert physical["state_kv_dtype"] == "torch.bfloat16" and not physical["snapshot"]
            assert physical["periodic_replay"] and physical["ring_length"] == 16
            assert info["max_total_num_tokens"] >= context
            runner.write(output/"physical.json",dict(physical=physical,capacity=info["max_total_num_tokens"]))
            for d in DATASETS:
                generate(engine,f"warm-{d}",freeze[d]["warm"][0]["input_ids"],32)
            for prompt in pending:
                case = freeze[prompt["group"]]["cases"][prompt["index"]]
                key = prompt["key"]
                assert case["id"] == prompt["prompt_id"]
                ids,meta,elapsed = generate(engine,key,case["input_ids"],CAP)
                engine.get_server_info()
                rows_path = output/"prefixes"/f"{key}.json"
                rows = read(rows_path) if rows_path.is_file() else []
                counts = [r["position"] for r in rows]
                expected = [r["position"] for r in prompt["samples"]]
                assert counts == expected, (key,counts,expected)
                assert prompt["archived_output_sha256"] == ids_hash(ids), (key,len(ids),"canonical fork")
                assert prompt["archived_finish"] == meta["finish_reason"]["type"]
                for row in rows:
                    pos = row["position"]
                    assert len(row["rounds"]) == len(plan["draft_depths"])*plan["repeats"]
                    assert ids_hash(case["input_ids"]+ids[:pos]) == row["prefix_sha256"]
                    for run in row["rounds"]:
                        if run["k"] == 3:
                            assert run["output"] == ids[pos:pos+len(run["output"])]
                receipt = dict(passed=True,key=key,prefixes=len(rows),elapsed_seconds=elapsed,
                               output_sha256=ids_hash(ids),output_tokens=len(ids),
                               entries=len(rows)*len(plan["draft_depths"])*plan["repeats"],
                               prefix_sha256=file_hash(rows_path),stop=meta["finish_reason"])
                runner.write(output/"receipts"/f"{key}.json",receipt)
                print("PAIR_PROMPT", key, len(rows), receipt["entries"], round(elapsed,2), flush=True)
        finally:
            engine.shutdown()
    for prompt in selected:
        key = prompt["key"]
        receipt = read(output/"receipts"/f"{key}.json")
        assert receipt["passed"] and receipt["prefix_sha256"] == file_hash(output/"prefixes"/f"{key}.json")
    runner.write(output/"complete.json",dict(passed=True,prompts=len(selected),phase=args.phase,
                                            positions=sum(len(p["samples"]) for p in selected)))


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--phase",choices=("qual","formal"),required=True)
    main(parser.parse_args())
