"""Report only completed Engine measurements and matched throughput ratios."""
import argparse
import json
from pathlib import Path
import re
from statistics import median


ARMS = ("fp", "leap", "full", "rift")
MODELS = ("gdn", "kda")
HORIZONS = ("10240", "40960", "81920")


def read(path):
    return json.loads(path.read_bytes())


def decode_logs(path, prompt, windows):
    acceptance = {point: [] for point in windows}
    pattern = re.compile(r"#full token: (\d+).*?accept len: ([\d.]+)")
    with path.open(errors="replace") as stream:
        counts = {"true": 0, "false": 0}
        for line in stream:
            if "Decode batch" not in line:
                continue
            if "cuda graph: True" in line:
                counts["true"] += 1
            elif "cuda graph: False" in line:
                counts["false"] += 1
            match = pattern.search(line)
            if match is not None:
                output_context = int(match[1])-prompt
                for point, window in windows.items():
                    if window["start"]["tokens"] <= output_context <= window["end"]["tokens"]:
                        acceptance[point].append(float(match[2]))
    return counts, acceptance


def collect(root):
    result = {}
    for model in MODELS:
        rows = {}
        binding = set()
        for arm in ARMS:
            path = root / f"{model}-{arm}"
            if not (path / "complete.json").is_file() or not (path / "exit.code").is_file():
                progress = path / "progress.json"
                rows[arm] = {"status": "incomplete", "progress": read(progress) if progress.is_file() else None}
                continue
            assert (path / "exit.code").read_text().strip() == "0"
            manifest = read(path / "manifest.json")
            seed = read(path / "request_seed.json")
            record = read(path / "result.json")
            binding.add((manifest["gpu"], manifest["question"], manifest["seed"], manifest["protocol_sha256"],
                         manifest["prompt_sha256"]))
            assert len(binding) == 1
            assert manifest["cap"] == record["count"] == 81920
            assert not seed["deterministic_inference"] and seed["explicit_seed"] == [1]
            assert set(record["windows"]) == set(HORIZONS)
            windows = {}
            for point in HORIZONS:
                window = record["windows"][point]
                start = window["start"]
                end = window["end"]
                first_round = start["verify_rounds"]
                last_round = end["verify_rounds"]
                rounds = last_round - first_round if first_round is not None and last_round is not None else 0
                eos = record["first_eos"]
                window["committed_per_verify"] = window["tokens"] / rounds if rounds else None
                window["contains_post_eos"] = eos is not None and eos < end["tokens"]
                windows[point] = window
            graph, acceptance = decode_logs(path / "worker.log", int(record["meta"]["prompt_tokens"]), windows)
            for point, values in acceptance.items():
                if values:
                    windows[point]["scheduler_log_median_committed_per_verify"] = median(values)
                    windows[point]["scheduler_log_samples"] = len(values)
            rows[arm] = {"status": "complete", "first_eos": record["first_eos"], "windows": windows,
                         "decode_graph_log_entries": graph,
                         "overall_verify_rounds": record["meta"].get("spec_verify_ct"),
                         "result": str(path / "result.json")}
        ratios = {}
        if all(rows[arm]["status"] == "complete" for arm in ARMS):
            for point in HORIZONS:
                speeds = {arm: rows[arm]["windows"][point]["tps"] for arm in ARMS}
                ratios[point] = {
                    f"{top}/{bottom}_change_percent": 100 * (speeds[top] / speeds[bottom] - 1)
                    for top, bottom in (("rift", "full"), ("rift", "leap"), ("rift", "fp"), ("full", "leap"))
                }
        result[model] = {"arms": rows, "ratios": ratios}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.root.resolve()), indent=2, allow_nan=False))
