"""Optional full-model tie-break on identical real prefixes and candidate IDs."""

from argparse import ArgumentParser
from array import array
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import long_decode
from trace_rounds import REQUEST_PREFIX


POINTS = (40960, 81920)
CAP = 64


def load(path):
    return json.loads(Path(path).read_text())


def freeze(root):
    inputs = load(root / "inputs/aime30.json")
    case = inputs["cases"][0]
    cap = root / "results/capture"
    archived, = load(cap / "requests.json")
    output = archived["output_ids"]
    frames = load(cap / "snapshots.json")
    specs = {}
    for point in POINTS:
        n = frames[str(point)]["history"]
        prompt = [*case["input_ids"], *output[:n - 178]]
        continuation = output[n - 178:n - 178 + CAP + 8]
        assert len(prompt) == n and len(continuation) == CAP + 8
        specs[str(point)] = dict(id=f"aime30-real-prefix-{point}", input_ids=prompt, prompt_tokens=n,
                                 input_sha256_uint32le=sha256(array("I", prompt).tobytes()).hexdigest(),
                                 candidates=continuation)
    return specs, inputs["warm"][0]


def install(output):
    import torch
    import attention
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    route = os.environ["GDN_TUNE_ROUTE"]
    if route.startswith("upstream"):
        import upstream

        upstream.install_live()
        mode = "extend"
    else:
        attention.SPLITS = int(route.rsplit("-", 1)[1])
        mode = "grouped"
    long_decode.table_a.install()
    attention.install(mode, output, False)
    long_decode.install_trace(output, False)

    prompts = load(output / "frozen.json")
    original = EAGLEWorkerV2.verify
    internal_state = Scheduler.get_internal_state
    buffers = {}
    records = []

    @wraps(original)
    def verify(self, batch, *args, **kwargs):
        if len(batch.reqs) != 1 or not batch.reqs[0].rid.startswith(REQUEST_PREFIX):
            return original(self, batch, *args, **kwargs)
        rid = batch.reqs[0].rid
        spec = prompts[rid.removeprefix(REQUEST_PREFIX)]
        window = buffers.get(rid)
        if window is None:
            window = torch.tensor(spec["candidates"], device=batch.spec_info.draft_token.device,
                                  dtype=batch.spec_info.draft_token.dtype)
            buffers[rid] = window
        position = batch.spec_info.positions[:1]
        last = batch.spec_info.draft_token.view(1, 4)
        indexes = position.long() - spec["prompt_tokens"] + torch.arange(1, 4, device=position.device)
        last[0, 1:].copy_(window.index_select(0, indexes))
        records.append((rid, torch.cat((position.to(last.dtype), last.flatten()))))
        return original(self, batch, *args, **kwargs)

    @wraps(internal_state)
    def finish(self, *args, **kwargs):
        result = internal_state(self, *args, **kwargs)
        if records:
            data = torch.stack([r for _, r in records]).cpu().tolist()
            long_decode.table_a.write(output / "candidates.json", [
                dict(rid=rid, first_query=row[0], candidates=row[1:])
                for (rid, _), row in zip(records, data, strict=True)
            ])
        return result

    EAGLEWorkerV2.verify = verify
    Scheduler.get_internal_state = finish


def run(route, output):
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs

    root = Path(os.environ["MOTIVATION_ROOT"])
    output.mkdir(parents=True)
    frozen, warm = freeze(root)
    long_decode.table_a.write(output / "frozen.json", frozen)
    os.environ.update(MOTIVATION_CONFIG="B-Replay", GDN_TUNE_ROUTE=route, REPLAY_LONG_OUTPUT=str(output.resolve()))
    fixture = load(root / "results/capture/manifest.json")
    props = torch.cuda.get_device_properties(0)
    assert "GPU-" + str(props.uuid).removeprefix("GPU-") == fixture["gpu_uuid"]
    ap = ArgumentParser()
    ServerArgs.add_cli_args(ap)
    argv = fixture["argv"].copy()
    for k in ("--model-path", "--speculative-draft-model-path"):
        argv[argv.index(k) + 1] = str(root / "models/Qwen3.5-9B")
    long_decode.table_a.write(output / "manifest.json", dict(route=route, cap=CAP, argv=argv,
         gpu=props.name, gpu_uuid=fixture["gpu_uuid"], input={h: v["input_sha256_uint32le"] for h, v in frozen.items()}))
    install(output)
    runtime = sglang.Engine(server_args=ServerArgs.from_cli_args(ap.parse_args(argv)))
    try:
        info = runtime.get_server_info()
        assert info["max_total_num_tokens"] >= max(d["prompt_tokens"] for d in frozen.values()) + CAP + 8
        long_decode.table_a.generate(runtime, [warm], 32, True)
        requests = []
        for p in POINTS:
            case = frozen[str(p)]
            rid = REQUEST_PREFIX + str(p)
            _, result = long_decode.measure(runtime, [case], [rid], CAP)
            requests.extend(result)
        long_decode.table_a.write(output / "requests.json", requests)
        runtime.get_server_info()
        for item in requests:
            assert item["output_tokens"] == CAP and item["cached_tokens"] == item["retractions"] == 0
        print("SHORT_TIE_BREAK_PASSED", route, flush=True)
    finally:
        runtime.shutdown()


def compare(root, routes):
    cases = []
    for route in routes:
        name = f"short-{route}"
        path = root / "results" / name
        assert (root / "ops" / f"{name}.exit").read_text().strip() == "0"
        rows = long_decode.read_rounds(path / "rounds.jsonl")
        by_pos = {(x["rid"], x["first_query"]): x["candidates"] for x in load(path / "candidates.json")}
        requests = {r["rid"]: r for r in load(path / "requests.json")}
        frames = {}
        for prev, row in zip(rows, rows[1:]):
            if row["mode"] != "DECODE" or prev["mode"] != "DECODE" or row["ids"] != prev["ids"]:
                continue
            rid, = row["ids"]
            start, end = row["before"][rid], row["after"][rid]
            if start < 8 or end <= start:
                continue
            r = requests[rid]
            first_query = r["prompt_tokens"] + start - 1
            candidates = by_pos[rid, first_query]
            key = (rid, first_query, tuple(r["output_ids"][:start]), tuple(candidates))
            assert row["verify_graph"] and row["graph"]["verify"]["graph_requests"] == 1 and row["target_query_rows"] == 4
            frames[key] = dict(wall_ms=(row["done_ns"] - prev["done_ns"]) / 1e6, committed=end - start)
        cases.append(frames)
    results = {}
    for point in POINTS:
        subset = [
            dict(first_query=k[1], drafts=k[-1], left=cases[0][k], right=cases[1][k])
            for k in sorted(cases[0].keys() & cases[1].keys()) if k[0] == REQUEST_PREFIX + str(point)
        ]
        if subset:
            results[str(point)] = dict(path_a=routes[0], path_b=routes[1], same_prefix_candidate_rounds=len(subset),
                                       b_over_a_wall_median=median(x["right"]["wall_ms"] / x["left"]["wall_ms"]
                                                                  for x in subset), paired=subset)
        else:
            results[str(point)] = dict(same_prefix_candidate_rounds=0)
    long_decode.table_a.write(root / "short-comparison.json", results)


if __name__ == "__mp_main__":
    install(Path(os.environ["REPLAY_LONG_OUTPUT"]))
elif __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("route")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.route, args.output)
