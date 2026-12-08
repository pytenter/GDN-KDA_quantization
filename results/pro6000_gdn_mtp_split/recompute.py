"""Recompute acceptance effects from the public counts by common-prefix group."""

from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "deployment_variants/20261207/pro6000_gdn_mtp_split"))
from aggregate import (CELLS, Observation, common_position_effect, contrast_report,
                       deployed_native_gap, describe)


def verify():
    summary = json.loads((HERE / "summary-recomputed.json").read_text())
    metadata = json.loads((HERE / "acceptance-counts.json").read_text())
    data = HERE / "acceptance-counts.jsonl.gz"
    assert sha256(data.read_bytes()).hexdigest() == metadata["sha256"]
    assert metadata["cells"] == ["/".join(cell) for cell in CELLS]

    groups = defaultdict(dict)
    archive = defaultdict(list)
    with gzip.open(data, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["request_id"], row["prefix_tokens"], row["prefix_sha256"]
            group = groups[row["group"]]
            assert key not in group
            values = row["accepted"]
            assert len(values) == len(CELLS) == len(row["verification"])
            assert all(type(value) is int and 0 <= value <= 3 for value in values)
            group[key] = {cell: Observation((), (), value, mode)
                          for cell, value, mode in zip(CELLS, values, row["verification"])}
            for cell, value in row.get("archived_accepted", {}).items():
                assert value == group[key][tuple(cell.split("/"))].accepted
                axis = "/".join(cell.split("/")[:2])
                archive[axis].append(Observation((), (), value))

    assert groups.keys() == summary["groups"].keys()
    bootstrap = summary["bootstrap"]
    repetitions, seed = bootstrap["draws"], bootstrap["seed"]
    for name, group in groups.items():
        paired = sorted(group.items())
        expected = summary["groups"][name]
        assert len(group) == expected["paired_prefixes"]
        assert len({key[0] for key in group}) == expected["paired_prompts"]
        for cell in CELLS:
            actual = describe([observations[cell] for _, observations in paired])
            assert actual == expected["cell_metrics"]["/".join(cell)]
        assert contrast_report(paired, repetitions, seed) == expected["paired_effects"]
        assert deployed_native_gap(paired, repetitions, seed) == expected["native_deployment_lq_minus_fp"]
        print(f"{name}: {len(group)} matched prefixes")
    for cell, observations in archive.items():
        assert describe(observations) == summary["archived_B"]["cells"][cell]
    assert common_position_effect(groups["F/native"], groups["F/common"], repetitions, seed) == (
        summary["F_common_minus_native_on_lq"])


if __name__ == "__main__":
    verify()
