"""Freeze 60 native-coordinate, ordinary-decoding W16 runs against the 256K protocol."""
import hashlib
import json
from pathlib import Path
import socket

from launch import CAMPAIGN, GPUS, HOST

HERE = Path(__file__).resolve().parent
OLD = HOST / "stage0-w16-20261203"
RELEASE = OLD / "software/5a7030ac5b516694aa8097808463ad495535c8c51d1bf280f606c38de2021018"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def verified(path, expected):
    blob = path.read_bytes()
    if digest(blob) != expected:
        raise ValueError(f"Source changed: {path}")
    return blob


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError(f"Existing file differs: {path}")


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def edit_one(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return data.replace(old, new)


def main():
    assert socket.gethostname() == "nlpg-3090-55"
    canonical = HOST / "canonical60"
    parent = verified(canonical / "run/kda/endpoint_protocol.json",
                      "b3bfe3d96c7865d8e61e7aff4fef2ada2148bdac132b05a4c9d5490c5520d4f0")
    original = verified(HOST / "gpu2/parent_256k_protocol.json",
                        "31bf461b0a2bcf1c78d21cd3bd595540389020d0865d619e41884d99f7aea4b5")
    p = json.loads(parent)
    historical = json.loads(original)
    assert p["formal_seeds"] == [1, 2] and p["context_length"] == 180224 and p["reserve_tokens"] == 512
    assert p["sampler"] == historical["sampler"] and set(p["cases"]) == {f"aime26_{n:02d}" for n in range(1, 31)}
    assert len(historical["cases"]) == 20
    for q, row in p["cases"].items():
        assert row["cap"] == 180224 - 512 - len(row["ids"])
        row["cap"] = 262144 - 512 - len(row["ids"])
        if q in historical["cases"]:
            assert row == historical["cases"][q]
    p.update(context_length=262144, cohort="kda_native_w16_256k_canonical60", formal_methods=["I8"],
             condition="0C", state=dict(interval=16, scale_axis="per K row, along V", basis="identity",
                                        storage="INT8 codes and FP32 scales", protected=0),
             decoding="ordinary", paired_176k_protocol_sha256=digest(parent), historical_256k_protocol_sha256=digest(original))
    blob = encoded(p)
    cpu = CAMPAIGN / "canonical60"
    put(cpu / "run/kda/endpoint_protocol.json", blob)
    for name in ("score.py", "study.py", "endpoint_protocol.py", "run.sh"):
        put(cpu / name, (canonical / name).read_bytes())

    code_sha = {"audit.py": "ead7efcb052da63c35f57a0df64ab79ab0d3918e619a07880f7f894e71ae8277",
                "fixture.py": "a29c7d2a63a20ff3dfc75041062d7f5fcef116bde20235c06a8ebe1ebcaac348",
                "kda_window.py": "6785e1eafc36bc431ea147aef12fadd598506d3e1777c3fc8cead6872cdc3f63",
                "window_kernel.py": "8785d7f9b97e65bc8b876dba820da526d046167a51a1fd721acf3854d5e06295"}
    entry_sha = {"gpu2": "47d3e0032c67c898be187559a2a55e0767ec7effcefcf0a1524c43dd8f9cba21",
                 "gpu3": "4e6b3d150266aff35d97fe02b6d66fc2b873a6c7599b8cb02c393cda55c11ac0"}
    assignment = {}
    for index, (slot, uuid) in enumerate(GPUS.items()):
        out = CAMPAIGN / slot
        release = CAMPAIGN / "software" / slot
        put(out / "endpoint_protocol.json", blob)
        for name, sha in code_sha.items():
            source = verified(RELEASE / name, sha)
            if name == "fixture.py":
                source = edit_one(source, b'for basis in ("I", "H"):', b'for basis in ("I",):')
            put(release / name, source)
        # The two installed SM86 loaders bind their own UUID and port. Preserve both.
        src = verified(HOST / slot / "ling_bench.py", entry_sha[slot])
        src = edit_one(src, b'from array import array', b'from pathlib import Path\nfrom array import array')
        src = edit_one(src, b'protocol=read(ROOT/"run/kda/endpoint_protocol.json")',
                       b'protocol=read(Path(os.environ["STAGE0_OUT"])/"endpoint_protocol.json")')
        src = edit_one(src, b'assert context==176*1024', b'assert context==256*1024')
        put(release / "ling_bench.py", src)
        for name in ("launch.py", "formal.py"):
            put(release / name, (HERE / name).read_bytes())
        keys = [(f"aime26_{q:02d}", seed) for seed in p["formal_seeds"] for q in range(index+1, 31, 2)]
        truncated = set()
        for q, seed in keys:
            cert = OLD / slot / "endpoints/formal" / q / str(seed) / "0C/validated.json"
            if cert.exists():
                v = json.loads(cert.read_bytes())
                assert v["protocol_sha256"] == digest(parent) and v["method"] == "0C" and v["sample"] == q and v["seed"] == seed
                if v["finish"] == "length":
                    assert v["token_count"] == 180224 - 512 - len(p["cases"][q]["ids"])
                    truncated.add((q, seed))
        assignment[slot] = [key for key in keys if key in truncated] + [key for key in keys if key not in truncated]
        print(slot, uuid, "assigned", len(keys), "prior length stops first", len(truncated), "first", assignment[slot][0])
    all_keys = [tuple(key) for group in assignment.values() for key in group]
    assert len(all_keys) == len(set(all_keys)) == 60
    put(CAMPAIGN / "assignment.json", encoded(dict(slots=assignment, uuids=GPUS, protocol_sha256=digest(blob),
        order="Same physical card as 176K. Previously length-truncated validated units first, then seed/question order.")))
    print("256K output cap range", min(r["cap"] for r in p["cases"].values()), max(r["cap"] for r in p["cases"].values()))


if __name__ == "__main__":
    main()
