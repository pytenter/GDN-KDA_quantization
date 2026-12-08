"""Compare original grouped F with the candidate-shared F at 32K, outside timing."""

from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import long_case
import paired_long
import paired_stage0
import validate_stage0


def examine(root):
    _, shared_manifest, _ = shared = paired_long.latest(root, "shared_f", 2, 0)
    if (reference := paired_long.latest(root, "fast_f", 2, 0)) is None:
        destination = paired_stage0.point(root, "fast_f", 2, 0) / str(time.time_ns())
        destination.parent.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", str(destination)]
        print("AUDIT START", destination, flush=True)
        with destination.with_suffix(".log").open("x") as log:
            process = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
        paired_stage0.save(destination / "exit.json", dict(returncode=process.returncode, argv=argv))
        process.check_returncode()
        reference = paired_long.latest(root, "fast_f", 2, 0)
        assert reference and reference[0] == destination
    assert paired_stage0.same_inputs(reference[1], shared_manifest)
    paths, traces, outputs, routes = {}, [], [], []
    for variant, (path, manifest, timing) in zip(("fast_f", "shared_f"), (reference, shared)):
        traces.append(paired_stage0.read(path / "model_replay.json"))
        outputs.append(validate_stage0.actual_trace(manifest, timing, traces[-1]))
        routes.append(validate_stage0.actual_path(timing))
        paths[variant] = validate_stage0.bind(path, validate_stage0.CORE)
    assert reference[1]["followup"]["files"] == shared_manifest["followup"]["files"]
    assert reference[1]["adaptation_sha256"] == shared_manifest["adaptation_sha256"]
    match = traces[0] == traces[1] and outputs[0] == outputs[1]
    match_selection = routes[0]["last_refresh"] == routes[1]["last_refresh"]
    result = dict(context=long_case.LENGTH, batch=2, exact_token_and_acceptance_trace=match,
                  exact_last_selection=match_selection, checked_token_counts={k: len(v) for k, v in outputs[1].items()},
                  first_differing_round={k: validate_stage0.first_difference(traces[0][k], traces[1][k])
                                         for k in ("warm_frames", "timed_frames", "accepted_per_round")},
                  receipts=paths)
    paired_stage0.save(root / "qualification" / "audit-candidate-sharing-32k.json", result)
    assert match and match_selection
    print("AUDIT PASS", result["checked_token_counts"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        long_case.run(SimpleNamespace(variant="fast_f", batch=2, repeat=0, check=True,
                                     base=Path(long_case.stage0_case.run_case.measure.DEFAULT_BASE),
                                     out=Path(sys.argv[2])))
    else:
        examine(Path(sys.argv[1]))
