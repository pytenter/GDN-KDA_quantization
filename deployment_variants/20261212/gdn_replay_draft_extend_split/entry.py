"""Replay frozen 40K/80K prefixes with two selectable draft-extension Graphs."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path

from draft_path import ROUTES
from trace_rounds import REQUEST_PREFIX


POINTS = (40960, 81920)
CAP = 256
QUAL_CAP = 40


def read(path):
    return json.loads(path.read_text())


def digest(ids):
    return sha256(array("I", ids).tobytes()).hexdigest()


def freeze(root):
    fixture = read(root / "inputs/aime30.json")
    original, = fixture["cases"]
    old, = read(root / "archive/requests.json")
    proto = read(root / "archive/manifest.json")
    assert old["case_id"] == original["id"] and old["prompt_tokens"] == original["prompt_tokens"] == 178
    assert digest(original["input_ids"]) == proto["inputs"][0]["input_sha256_uint32le"]
    assert digest(old["output_ids"]) == old["output_sha256"] and len(old["output_ids"]) == 81920
    prompts = {}
    for point in (4096, *POINTS):
        n = point - CAP
        ids = [*original["input_ids"], *old["output_ids"][:n]]
        prompts[point] = dict(id=f"aime30-real-{point}", prompt_tokens=len(ids), input_ids=ids,
                              archived_output_tokens=n, input_sha256_uint32le=digest(ids))
    return proto, prompts, fixture["warm"][0], old["output_sha256"]


def install(output):
    import attention
    import draft_path
    import observe
    import runner
    import trace_rounds

    runner.install()
    attention.SPLITS = 32
    attention.install("grouped", output, False)
    trace_rounds.install(output, False)
    scope = dict(route="extend", capture=None)
    shapes = draft_path.install(scope)
    observe.install(output, scope, shapes)


def main(output, repeat, smoke_only):
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs
    import long_decode
    import runner
    from reduce import qualify, summarize

    root = Path(os.environ["MOTIVATION_ROOT"])
    output = output.resolve()
    output.mkdir(parents=True)
    proto, prompts, warm, archived_sha = freeze(root)
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and props.name == proto["gpu"] == "NVIDIA GeForce RTX 4090"
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == proto["gpu_uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]
    argv = proto["argv"]
    for flag in ("--model-path", "--speculative-draft-model-path"):
        argv[argv.index(flag) + 1] = str(root / "models/Qwen3.5-9B")
    args_parser = ArgumentParser()
    ServerArgs.add_cli_args(args_parser)
    server_args = ServerArgs.from_cli_args(args_parser.parse_args(argv))
    os.environ.update(MOTIVATION_CONFIG="B-Replay", DRAFT_SPLIT_OUTPUT=str(output))
    runner.write(output / "frozen.json", prompts)
    runner.write(output / "manifest.json", dict(
        gpu=props.name, gpu_uuid=proto["gpu_uuid"], argv=argv, sglang=sglang.__version__,
        torch=torch.__version__, target_splits=32, draft_splits=32, cap=CAP, qualification_cap=QUAL_CAP,
        model=proto["checkpoint"], source_output_sha256=archived_sha, repeats=repeat,
        prefix_sha256={p: item["input_sha256_uint32le"] for p, item in prompts.items()},
        timing="same engine, paired prompts, interleaved variants, excludes prefill and diagnostic rounds",
    ))
    install(output)
    runtime = sglang.Engine(server_args=server_args)
    requests = []
    try:
        info = runtime.get_server_info()
        assert info["max_total_num_tokens"] >= max(p["prompt_tokens"] for p in prompts.values()) + CAP + 8
        internal, = info["internal_states"]
        physical = internal["motivation"]
        assert physical["buffers"]["temporal"]["dtype"] == "torch.float32"
        assert physical["state_kv_dtype"] == "torch.bfloat16" and physical["periodic_replay"]
        assert not physical["snapshot"] and physical["ring_length"] == 16
        assert internal["effective_max_running_requests_per_dp"] == 1
        runner.write(output / "physical.json", dict(
            physical=physical, available_kv_tokens=info["max_total_num_tokens"],
            memory_usage=internal["memory_usage"],
        ))
        runner.generate(runtime, [warm], 32, True)

        def run(phase, point, i, route, cap):
            case = prompts[point]
            rid = f"{REQUEST_PREFIX}{phase}-{point}-{i}-{route}"
            elapsed, rows = long_decode.measure(runtime, [case], [rid], cap)
            row, = rows
            assert row["prompt_tokens"] == case["prompt_tokens"]
            assert row["output_tokens"] == cap and row["finish_reason"]["type"] == "length"
            assert row["cached_tokens"] == row["retractions"] == 0
            requests.append(dict(**row, phase=phase, point=point, repeat=i, route=route, seconds=elapsed,
                                 input_sha256=case["input_sha256_uint32le"]))
            runner.write(output / "requests.json", requests)
            print("REQUEST", phase, point, i, route, round(elapsed, 3), row["verify_rounds"], flush=True)

        for p in ((4096,) if smoke_only else (4096, *POINTS)):
            for route in ROUTES:
                run("qual", p, 0, route, QUAL_CAP)
            runtime.get_server_info()
            qualify(output)
            print("QUALIFIED", p, flush=True)
        if not smoke_only:
            for i in range(repeat):
                for p in (POINTS if i % 2 == 0 else POINTS[::-1]):
                    for route in (ROUTES if i % 2 == 0 else ROUTES[::-1]):
                        run("timing", p, i, route, CAP)
                runtime.get_server_info()
                summarize(output, repeats=i + 1)
                print("PAIRED_REPEAT", i + 1, flush=True)
        runner.write(output / "complete.json", dict(passed=True, smoke_only=smoke_only, requests=len(requests)))
    finally:
        runtime.shutdown()


if __name__ == "__mp_main__":
    install(Path(os.environ["DRAFT_SPLIT_OUTPUT"]))
elif __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    main(args.output, args.repeats, args.smoke_only)
