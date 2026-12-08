"""Probe an initialized batch or time a complete 8K batch with the frozen runners."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parent.parent
spec = spec_from_file_location("frozen_batch128_case", SOURCE / "pro6000_batch128/run_case.py")
runner = module_from_spec(spec)
spec.loader.exec_module(runner)


def repeat_inputs(loader, base, model, length, batch):
    if model != "kda":
        return loader(base, model, length, batch)
    book = base / "experiments/pro6000_gdn_kda_decode_20261206/inputs/ling_prompts.json"
    count = len(runner.capacity.read(book)["ordered"])
    if batch <= count:
        return loader(base, model, length, batch)
    originals, metadata, digest = loader(base, model, length, count)
    order = list(originals)
    inputs, rows = {}, {}
    for i in range(batch):
        copy, offset = divmod(i, count)
        source = order[offset]
        key = source if copy == 0 else f"{source}__repeat{copy}"
        inputs[key] = originals[source]
        rows[key] = dict(metadata[source], source_id=source, repeat_index=copy)
    return inputs, rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=runner.capacity.BASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("gdn", "kda"), required=True)
    parser.add_argument("--precision", choices=("fp", "lq"), required=True)
    parser.add_argument("--strategy", choices=("A", "B", "F"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--kv-cache-bytes", type=int, required=True)
    parser.add_argument("--probe", action="store_true")
    args=parser.parse_args()
    args.length=8192
    import measure

    check, load = runner.admission, measure.load_inputs

    def admission(engine, request_id, config, torch, warm):
        result = check(engine, request_id, config, torch, warm)
        if args.probe:
            minimum = result["blocks"]["minimum_measured_end"]["total_blocks"]
            result["admitted"] = minimum <= result["free_blocks"]
            result["executed_prefill"] = False
            runner.capacity.save(args.out/"capacity_admission.json", result)
            raise SystemExit(0 if result["admitted"] else runner.capacity.POOL_TOO_SMALL)
        return result

    try:
        with (patch.object(runner,"admission",admission),
              patch.object(measure,"load_inputs",lambda *x: repeat_inputs(load,*x))):
            runner.run(args)
    except runner.CapacityRejection as e:
        print(f"CAPACITY_BLOCK_POOL {e}",flush=True)
        raise SystemExit(runner.capacity.POOL_TOO_SMALL) from e


if __name__=="__main__":
    main()
