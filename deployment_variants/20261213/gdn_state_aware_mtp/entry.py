"""Collect real causal telemetry on the original and dense replay cohorts."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os
import time

from prepare import CAP, DATASETS, file_hash, ids_hash, read
import runner


def install():
    from features import Collector
    import paired

    runner.install()
    phase = os.environ["STATE_PHASE"]
    plan = read(Path(os.environ["STATE_PLAN"]))
    output = Path(os.environ["STATE_OUTPUT"])
    paired.install(plan,output,phase=="qual",Collector(output,phase))


def generate(engine,key,inputs,cap):
    params = dict(temperature=0,top_k=1,top_p=1.0,sampling_seed=1,max_new_tokens=cap,
                  ignore_eos=False,no_stop_trim=True)
    start = time.perf_counter()
    for packet in engine.generate(input_ids=inputs,sampling_params=params,rid=key,stream=True):
        pass
    elapsed = time.perf_counter()-start
    meta = packet["meta_info"]
    assert meta["prompt_tokens"]==len(inputs) and meta["id"]==key
    assert meta.get("cached_tokens",0)==meta.get("num_retractions",0)==0
    ids = packet["output_ids"]
    assert meta["completion_tokens"] == len(ids)
    return ids,meta,elapsed


def canon_history(path, ids):
    source = read(path)
    rows = []
    for row in source:
        pos = row["position"]
        if pos >= len(ids):
            break
        n = min(row["committed"],len(ids)-pos)
        assert row["output"][:n] == ids[pos:pos+n] and n>0
        rows.append(dict(**row,effective=n))
    assert rows[0]["position"]==1 and rows[-1]["position"]+rows[-1]["effective"]==len(ids)
    return rows


def old_comparison(original, rows):
    frozen = {p["position"]:p for p in original}
    matches = seen = 0
    for p in rows:
        if p["position"] not in frozen:
            continue
        previous = frozen[p["position"]]
        assert p["prefix_sha256"] == previous["prefix_sha256"]
        earlier = {(r["k"],r["repeat"]):r for r in previous["rounds"]}
        for row in p["rounds"]:
            old = earlier[row["k"],row["repeat"]]
            seen += 1
            matches += all(row[k] == old[k] for k in ("candidates","output","accepted","reference_output"))
    return dict(matched=matches,total=seen)


def main(a):
    import numpy as np
    import sglang
    import torch
    import triton
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    out = a.output.resolve()
    for folder in ("prefixes","receipts","history","features","effective-history"):
        (out/folder).mkdir(parents=True,exist_ok=True)
    stage = "original" if a.phase == "qual" else a.phase
    plan_path = root/f"plan-{stage}.json"
    plan = read(plan_path)
    archive = plan["archived_manifest"]
    files = {d:read(root/"inputs"/f"{d}.json") for d in DATASETS}
    assert all(file_hash(root/"inputs"/f"{d}.json")==plan["input_files"][d] for d in DATASETS)
    held = read(root/"holdout-inputs.json")["cases"]
    props = torch.cuda.get_device_properties(0)
    assert props.name==archive["gpu"]=="NVIDIA GeForce RTX 4090"
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert "GPU-"+str(props.uuid).removeprefix("GPU-")==archive["gpu_uuid"]
    flags = SimpleNamespace(config="B-Replay",eager=False,batch=1,mem_fraction=.94,port=33792,phase="speed")
    capacity = int(archive["argv"][archive["argv"].index("--context-length")+1])
    argv = runner.flags(flags,root/"models/Qwen3.5-9B",capacity,capacity+32,4096)
    argv[argv.index("--speculative-num-steps")+1] = "7"
    argv[argv.index("--speculative-num-draft-tokens")+1] = "8"
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = ServerArgs.from_cli_args(parser.parse_args(argv))
    manifest = dict(phase=a.phase,plan_sha256=file_hash(plan_path),holdout_sha256=file_hash(root/"holdout-inputs.json"),
                    canonical_depth=3,reference_depth=7,ring_slots=16,full_history=True,graph=True,
                    gpu_uuid=archive["gpu_uuid"],gpu=props.name,checkpoint=archive["model"],argv=argv,
                    sglang=sglang.__version__,cuda=torch.version.cuda,torch=torch.__version__,
                    triton=triton.__version__,runtime=str(Path(sglang.__file__).resolve()),
                    telemetry="diagnostic reductions outside verification/draft timing",
                    anchored_state="last processed token of last accepted prefix, excludes the unprocessed bonus")
    if (out/"manifest.json").exists():
        assert read(out/"manifest.json")==manifest
    else:
        runner.write(out/"manifest.json",manifest)
    os.environ.update(STATE_PHASE=a.phase,STATE_PLAN=str(plan_path),STATE_OUTPUT=str(out),MOTIVATION_CONFIG="B-Replay")
    items = plan["prompts"]
    if a.phase=="qual":
        items = [min((r for r in items if r["group"]==d),key=lambda r:r["archived_output_tokens"]) for d in DATASETS]
    todo = [p for p in items if not (out/"receipts"/f"{p['key']}.json").exists()]
    if todo:
        install()
        engine = sglang.Engine(server_args=parsed)
        try:
            info = engine.get_server_info()
            internal, = info["internal_states"]
            physical = internal["motivation"]
            assert physical["periodic_replay"] and physical["ring_length"]==16
            assert physical["buffers"]["temporal"]["dtype"]=="torch.float32"
            assert physical["state_kv_dtype"]=="torch.bfloat16"
            runner.write(out/"physical.json",physical)
            for d in DATASETS:
                generate(engine,f"warm-{d}",files[d]["warm"][0]["input_ids"],32)
            for prompt in todo:
                key = prompt["key"]
                case = held[key] if prompt["role"]=="holdout" else files[prompt["group"]]["cases"][prompt["index"]]
                assert case["id"]==prompt["prompt_id"] and ids_hash(case["input_ids"])==prompt["input_sha256"]
                ids,meta,elapsed = generate(engine,key,case["input_ids"],CAP)
                engine.get_server_info()
                history_path = out/"history"/f"{key}.json"
                history = canon_history(history_path,ids)
                effective = out/"effective-history"/f"{key}.json"
                runner.write(effective,history)
                record = dict(passed=True,key=key,prompt_id=prompt["prompt_id"],output_ids=ids,
                              output_tokens=len(ids),output_sha256=ids_hash(ids),stop=meta["finish_reason"],
                              natural_rounds=len(history),effective_history_sha256=file_hash(effective),
                              elapsed_seconds=elapsed,prefixes=0,round_timings=0)
                if a.phase != "discover":
                    prefix_path = out/"prefixes"/f"{key}.json"
                    signals_path = out/"features"/f"{key}.npz"
                    rows = read(prefix_path)
                    assert record["output_sha256"]==prompt["archived_output_sha256"]
                    assert record["stop"]["type"]==prompt["archived_finish"]
                    assert [r["position"] for r in rows]==[r["position"] for r in prompt["samples"]]
                    assert all(ids_hash(case["input_ids"]+ids[:r["position"]])==r["prefix_sha256"] for r in rows)
                    with np.load(signals_path,allow_pickle=False) as features:
                        assert features["position"].tolist()==[r["position"] for r in rows]
                        assert features["mtp"].shape==(len(rows),7,7)
                        assert np.isfinite(features["exact"]).all() and np.isfinite(features["mtp"]).all()
                    earlier = root/"previous/results/formal/prefixes"/f"{key}.json"
                    if earlier.exists():
                        record["archive_crosscheck"] = old_comparison(read(earlier),rows)
                    record.update(prefixes=len(rows),round_timings=sum(len(p["rounds"]) for p in rows),
                                  prefix_sha256=file_hash(prefix_path),feature_sha256=file_hash(signals_path))
                runner.write(out/"receipts"/f"{key}.json",record)
                print("STATE_PROMPT",a.phase,key,record["prefixes"],record["natural_rounds"],
                      round(elapsed,2),record.get("archive_crosscheck"),flush=True)
        finally:
            engine.shutdown()
    receipts = [read(out/"receipts"/f"{r['key']}.json") for r in items]
    assert all(r["passed"] for r in receipts)
    runner.write(out/"complete.json",dict(passed=True,phase=a.phase,prompts=len(items),
        prefixes=sum(r["prefixes"] for r in receipts),round_timings=sum(r["round_timings"] for r in receipts)))


if __name__=="__mp_main__":
    if os.environ.get("STATE_ONLINE")=="1":
        import online
        online.install()
    else:
        install()
elif __name__=="__main__":
    if os.environ.get("STATE_ONLINE")=="1":
        import online
        online.cli()
    else:
        p=ArgumentParser(description=__doc__)
        p.add_argument("output",type=Path)
        p.add_argument("--phase",required=True,choices=("qual","original","discover","dense"))
        main(p.parse_args())
