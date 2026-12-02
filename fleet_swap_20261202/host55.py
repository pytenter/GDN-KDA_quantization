"""Route unclaimed Canonical60 blocks to two independently qualified 3090s."""
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

from prepare import KPROTO, LG1, read, sha, sub, verify_deployed, write
from placement import EXP_SHA, EXT, NEW, OPS

ROOT55 = Path("/srv/recurrent-aux/kda-176k-20261202")
DEVICES = {
    "gpu2": "GPU-ea000005-0000-4000-8000-000000000005",
    "gpu3": "GPU-ea000006-0000-4000-8000-000000000006",
}
PAIR_LIST = {
    "gpu2": [[5, 1], [5, 2], [1, 2], [16, 2], [20, 2], [26, 2]],
    "gpu3": [[7, 1], [7, 2], [4, 2], [17, 2], [23, 2], [29, 2]],
}


def reserve():
    old = OPS / "assignment.json"
    parent = read(old)["models"]["kda"]
    assert parent["protocol"] == EXP_SHA and parent["legacy_protocol"] == KPROTO
    selected = [tuple(pair) for group in PAIR_LIST.values() for pair in group]
    assert len(selected) == len(set(selected)) and all(list(p) in parent["pairs"]["ling0"] for p in selected)
    record = dict(devices=DEVICES, pairs=PAIR_LIST, methods=parent["methods"],
                  parent_assignment_sha256=sha(old), protocol=EXP_SHA, legacy_protocol=KPROTO)
    path = OPS / "host55/placement.json"
    if not path.exists():
        for q, seed in selected:
            for root in (EXT, NEW):
                group = root / "run/kda/endpoints/formal" / f"aime26_{q:02}" / str(seed)
                assert not any(group.glob("*/*.json")), group
    write(path, record)


def owners(plan):
    assert plan["devices"] == DEVICES and plan["pairs"] == PAIR_LIST
    return {tuple(pair): slot for slot, group in plan["pairs"].items() for pair in group}


def install():
    inputs = read(ROOT55 / "ops/inputs_manifest.json")
    for name, expected in inputs.items():
        assert sha(ROOT55 / name) == expected, name
    assets = ROOT55 / "assets"
    model = assets / "models/Ling-3.0-tiny"
    template = ROOT55 / "template"
    weights = read(ROOT55 / "ops/ling-source.json")["files"]
    manifest = read(template / "run/kda/checkpoint_manifest.json")["checked_files"]
    assert set(weights) == {k for k in manifest if k.endswith(".safetensors")} and len(weights) == 32
    for name, expected in manifest.items():
        with (model / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == expected, name
        if name in weights:
            assert expected == weights[name]["sha256"] and (model / name).stat().st_size == weights[name]["bytes"]
    write(ROOT55 / "ops/checkpoint-verified.json", dict(files=manifest, weight_bytes=sum(x["bytes"] for x in weights.values())))
    assert sha(template / "run/kda/endpoint_protocol.json") == KPROTO
    assert sha(ROOT55 / "ops/canonical60-protocol.json") == EXP_SHA
    assert read(ROOT55 / "ops/canonical60-protocol.json")["frozen_masks"] == sha(template / "run/kda/fit/masks_frozen.json")
    for slot, uuid in DEVICES.items():
        dest = ROOT55 / slot
        if dest.exists():
            assert verify_deployed(dest)["uuid"] == uuid
            continue
        with tempfile.TemporaryDirectory(dir=ROOT55) as directory:
            stage = Path(directory) / slot
            shutil.copytree(template, stage)
            # Keep the 4090 reference immutable. Build native reference tokens on this GPU.
            shutil.rmtree(stage / "run/kda/endpoints/smoke")
            for name in ("kda_fused_audit.py", "kda_kernel_check.py", "ling_bench.py", "run.sh", "kda_fused.sh"):
                file = stage / name
                sub(file, [(LG1, uuid.removeprefix("GPU-"))])
                if name == "ling_bench.py":
                    sub(file, [('"--port","32478"', f'"--port","{33178 + int(slot[-1])*100}"')])
                    sub(file, [('    import sglang.benchmark.one_batch as bench',
                                '    from host55_router import install\n    router = install()\n    import sglang.benchmark.one_batch as bench'),
                               ('runtime=dict(checkpoint=str(KMODEL)', 'runtime=dict(moe_router=router,checkpoint=str(KMODEL)')])
                if name.endswith(".sh"):
                    file.write_text(file.read_text().replace("/srv/recurrent-assets", str(assets)))
                    sub(file, [("set -euo pipefail", f"set -euo pipefail\nexport RECURRENT_STUDY_ASSETS={assets}")])
                    if name == "run.sh":
                        sub(file, [(f"py={assets}/.conda/envs/ling-kda/bin/python",
                                    f"py={assets}/.conda/envs/ling-sglang-aime26/bin/python")])
            source = read(template / "build.json")["source_sha256"]
            files = {n: sha(stage / n) for n in source}
            changed = {n: {"old": source[n], "new": h} for n, h in files.items() if h != source[n]}
            assert set(changed) == {"kda_fused_audit.py","kda_kernel_check.py","ling_bench.py","run.sh","kda_fused.sh"}
            shutil.copy2(Path(__file__).with_name("host55_router.py"), stage/"host55_router.py")
            files["host55_router.py"]=sha(stage/"host55_router.py")
            write(stage / "deployment.json", dict(uuid=uuid, files=files, changed=changed, protocol=KPROTO))
            stage.rename(dest)
    # Shared scoring tree contains no GPU code and has its own canonical protocol.
    output = ROOT55 / "canonical60"
    (output / "run/kda").mkdir(parents=True, exist_ok=True)
    for name in ("study.py", "score.py", "endpoint_protocol.py", "run.sh"):
        src, target = ROOT55 / "gpu2" / name, output / name
        if not target.exists():
            shutil.copy2(src, target)
        assert sha(target) == sha(src)
    target = output / "run/kda/endpoint_protocol.json"
    if not target.exists():
        shutil.copy2(ROOT55 / "ops/canonical60-protocol.json", target)
    assert sha(target) == EXP_SHA


if __name__ == "__main__":
    {"install": install, "reserve": reserve}[sys.argv[1]]()
