"""Rerun qualification with the original refresh on the same source snapshot."""

from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import optimized_case
import ranking
import rift_vllm


def main():
    # Supplying the old scorer here keeps every other engine and graph setup
    # identical to the one-scan qualification run, including warmup.
    with patch.object(ranking, "rank_remote", rift_vllm.rank_remote):
        optimized_case.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    path = out / "manifest.json"
    manifest = optimized_case.read(path)
    assert manifest["optimized_f"]["checking"]
    manifest["optimized_f"]["decode_refresh"] = "original_two_scan_control"
    manifest["refresh_control_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    optimized_case.measure.save(path, manifest)
    rank_path = out / "refresh_kernel.json"
    rank = optimized_case.read(rank_path)
    rank["implementation"] = "rift_indices.rank_remote_two_scan_control"
    optimized_case.measure.save(rank_path, rank)


if __name__ == "__main__":
    main()
