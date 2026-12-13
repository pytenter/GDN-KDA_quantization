"""Run the existing B-Replay harness with opt-in kernel or milestone diagnostics."""

from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import long_decode as baseline
from study_trace import install as install_study_trace


MILESTONES = (10240, 40960, 81920)
WINDOW = 2048
MODE = os.environ["GDN_STUDY_MODE"]
ROOT = Path(os.environ["MOTIVATION_ROOT"])


def configure():
    trace = baseline.install_trace

    def install(output, profile):
        trace(output, profile)
        install_study_trace(output, MODE)

    baseline.install_trace = install
    if MODE == "positions":
        fixture = ROOT / "inputs/aime30.json"
        expect = (ROOT / "inputs/aime30.sha256").read_text().strip()
        assert baseline.digest(fixture) == expect
        cases = json.loads(fixture.read_text())["cases"]
        assert len(cases[0]["input_ids"]) == 178
        assert sha256(array("q", cases[0]["input_ids"]).tobytes()).hexdigest() == (
            "b1d616f3bcc8f64b69770fdd333684321cee6463ff2db2755deaca147187eff4"
        )
        baseline.INPUT_SHA["aime30"] = expect
        baseline.CAP = MILESTONES[-1]
        baseline.measure = measure_stream
        original_flags = baseline.table_a.flags

        def flags(args, *rest):
            argv = original_flags(args, *rest)
            argv[argv.index("--stream-interval") + 1] = "64"
            return argv

        baseline.table_a.flags = flags


def measure_stream(engine, cases, rids, count):
    assert len(cases) == len(rids) == 1 and count == MILESTONES[-1]
    case, rid = cases[0], rids[0]
    info = engine.get_server_info()
    pool = info["max_total_num_tokens"]
    required = case["prompt_tokens"] + count + 8
    headroom = min(pool, info["context_length"]) - required
    physical = {"kv_pool": pool, "context_length": info["context_length"], "required": required,
                "headroom_after_final_verify": headroom, "cap": count}
    output = Path(os.environ["REPLAY_LONG_OUTPUT"])
    baseline.table_a.write(output / "capacity.json", physical)
    assert headroom >= 0, physical
    params = dict(temperature=0, top_k=1, top_p=1.0, sampling_seed=1, max_new_tokens=count,
                  ignore_eos=True, no_stop_trim=True)
    stops = set(json.loads((ROOT / "inputs/aime30.json").read_text())["stop_token_ids"])
    events = []
    windows = {}
    first_eos = None
    start = perf_counter()
    for item in engine.generate(input_ids=case["input_ids"], sampling_params=params, rid=rid, stream=True):
        now = perf_counter() - start
        meta = item["meta_info"]
        n = meta["completion_tokens"]
        last = events[-1]["tokens"] if events else 0
        if n <= last:
            continue
        events.append({"tokens": n, "seconds": now, "verify_rounds": meta.get("spec_verify_ct")})
        if first_eos is None:
            first_eos = next((i for i in range(last + 1, n + 1) if item["output_ids"][i - 1] in stops), None)
        for horizon in MILESTONES:
            if n >= horizon and horizon not in windows:
                local = next((event for event in events[:-1] if event["tokens"] >= horizon - WINDOW), None)
                low = local if local is not None else events[-2]
                end = events[-1]
                windows[horizon] = dict(start=low, end=end, tokens=n-low["tokens"],
                                        seconds=now-low["seconds"], horizon=horizon,
                                        left_window_expanded=local is None,
                                        includes_post_eos=first_eos is not None and n > first_eos)
        if n // 1024 > last // 1024:
            baseline.table_a.write(output / "progress.json", dict(tokens=n, seconds=now, windows=windows))
    elapsed = perf_counter() - start
    ids = item["output_ids"]
    assert len(ids) == count and meta["id"] == rid
    baseline.table_a.write(output / "stream.json", dict(events=events, windows=windows, first_eos=first_eos,
                                                       sampling=params, prompt_tokens=case["prompt_tokens"]))
    return elapsed, [dict(rid=rid, case_id=case["id"], prompt_tokens=meta["prompt_tokens"],
                          output_tokens=meta["completion_tokens"], output_ids=ids,
                          output_sha256=sha256(array("I", ids).tobytes()).hexdigest(),
                          finish_reason=meta["finish_reason"], cached_tokens=meta.get("cached_tokens"),
                          retractions=meta.get("num_retractions"), verify_rounds=meta.get("spec_verify_ct"),
                          accepted_drafts=meta.get("spec_accepted_drafts"),
                          proposed_drafts=meta.get("spec_proposed_drafts"))]


if __name__ in ("__main__", "__mp_main__"):
    configure()
    if __name__ == "__mp_main__":
        baseline.install()
    else:
        raise SystemExit(baseline.main())
