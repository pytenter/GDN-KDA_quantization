"""Recreate the existing 256K question manifest byte-for-byte, then assign the new arm."""
import hashlib
import json
from pathlib import Path
import sys


NATIVE_176 = "b3bfe3d96c7865d8e61e7aff4fef2ada2148bdac132b05a4c9d5490c5520d4f0"
NATIVE_256 = "71100b47ef5035ab7db48e3c29dd2e01d45472340e060182803291314b54d38f"
UPSTREAM = "cd137e74928ce7284aef087233a390360d3ff073"
ARM = "Ling_LeapQuant_W16_R4"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflict with existing file: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def prepare(parent, out):
    data = parent.read_bytes()
    assert digest(data) == NATIVE_176
    p = json.loads(data)
    assert p["context_length"] == 180224 and p["formal_seeds"] == [1,2]
    assert list(sorted(p["cases"])) == [f"aime26_{j:02d}" for j in range(1,31)]
    for row in p["cases"].values():
        assert row["cap"] + 512 + len(row["ids"]) == 180224
        row["cap"] = 262144 - 512 - len(row["ids"])
    p.update(context_length=262144, cohort="kda_native_w16_256k_canonical60", formal_methods=["I8"],
             condition="0C", state=dict(interval=16, scale_axis="per K row, along V", basis="identity",
                                       storage="INT8 codes and FP32 scales", protected=0),
             decoding="ordinary", paired_176k_protocol_sha256=NATIVE_176,
             historical_256k_protocol_sha256="31bf461b0a2bcf1c78d21cd3bd595540389020d0865d619e41884d99f7aea4b5")
    baseline = encode(p)
    assert digest(baseline) == NATIVE_256
    out.mkdir(exist_ok=True, parents=True)
    freeze(out / "native_256k_protocol.json", baseline)
    by_slot = {slot: [] for slot in "abc"}
    for seed in p["formal_seeds"]:
        for index, name in enumerate(sorted(p["cases"])):
            by_slot["abc"[index % 3]].append([name, seed])
    assert len({tuple(pair) for pairs in by_slot.values() for pair in pairs}) == 60
    freeze(out / "plan.json", encode(dict(arm=ARM, paired_protocol_sha256=NATIVE_256, slots=by_slot,
        upstream_commit=UPSTREAM, checkpoint="inclusionAI/Ling-3.0-tiny", basis="I", protected_channels=0,
        speculative=False, window=16, window_updates="original Ling 0C FP32", rank=4,
        iterations={"prefill":3,"decode_flush":1}, factorization_seed=0, factors="FP16 U and Q",
        residual="two FP32 scales Sk and Sv, signed INT8, nearest-even", context=262144,
        adapter="SGlang plus Ada Triton; FP32 reductions and modified Gram-Schmidt",
        upstream_flush="TileLang TMA, CholeskyQR2; floating-point kernel arithmetic differs")))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
