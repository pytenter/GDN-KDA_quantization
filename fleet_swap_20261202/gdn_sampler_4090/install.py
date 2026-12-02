"""Install the tested sampler adapter before a rental slot starts formal GDN work."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ENTRIES = ("gdn_sglang.py", "gdn_cuda_graph/gdn_sglang_graph.py")
HELPERS = ("noise.cu", "qwen_rng.py", "qwen_noise.so")
IMPORT = "from gdn_speed_fixture import DEST, LABELS, STEPS, WARM, fixture, measure, official, sampler_test\n"
ADAPTER = ("import gdn_speed_fixture as sampler_fixture_module\n"
           "from qwen_rng import bind as bind_reference_rng, identity as reference_rng_identity\n"
           "official = bind_reference_rng(sampler_fixture_module)\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        os.fchmod(tmp.fileno(), path.stat().st_mode & 0o777 if path.exists() else 0o644)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def render(path, source):
    source = source.decode()
    marker = '        runtime["backend_id"]=content_sha('
    assert source.count(IMPORT) == source.count(marker) == 1, path
    source = source.replace(IMPORT, IMPORT + ADAPTER)
    source = source.replace(marker, '        runtime["sampler_execution"]=reference_rng_identity()\n' + marker)
    compile(source, str(path), "exec")
    return source.encode()


def install(root):
    evidence_file = HERE / "checked_slot0.json"
    reference = (HERE / "reference.json").read_bytes()
    evidence = json.loads(evidence_file.read_bytes())
    assert evidence["reference_sha256"] == digest(reference)
    oracle = json.loads(reference)
    for key in ("noise", "sampler", "synthetic"):
        assert evidence[key] == oracle[key]
    assert len(oracle["noise"]) == 12 and sum(map(len, oracle["sampler"].values())) == 50 and len(oracle["synthetic"]) == 20
    helper_data = {n:(HERE/n).read_bytes() for n in HELPERS}
    assert {n:digest(data) for n,data in helper_data.items()} == evidence["implementation_files"]
    backup = HERE / "originals" / root.name
    backup.mkdir(parents=True, exist_ok=True)
    manifest = root / "deployment.json"
    old_manifest = backup / "deployment.json"
    if not old_manifest.exists():
        deployed = json.loads(manifest.read_bytes())
        assert "sampler_execution" not in deployed
        assert all(digest((root/n).read_bytes()) == h for n,h in deployed["files"].items())
        for n in ENTRIES:
            atomic(backup/n, (root/n).read_bytes())
        atomic(old_manifest, manifest.read_bytes())
    original = json.loads(old_manifest.read_bytes())
    targets = helper_data.copy()
    for n in ENTRIES:
        src = (backup/n).read_bytes()
        assert digest(src) == original["files"][n]
        targets[n] = render(n, src)
    proof = {"reference_sha256":digest(reference), "verification_sha256":digest(evidence_file.read_bytes()),
             "reference_gpu":oracle["uuid"], "tested_gpu":evidence["uuid"],
             "files":{n:digest(data) for n,data in helper_data.items()}}
    updated = json.loads(old_manifest.read_bytes())
    for n,data in targets.items():
        updated["files"][n] = digest(data)
        if n in ENTRIES:
            updated["changed"][n]["new"] = digest(data)
    updated["sampler_execution"] = proof
    if json.loads(manifest.read_bytes()) == updated and all(digest((root/n).read_bytes()) == h for n,h in updated["files"].items()):
        return
    assert not (root.parent/"devices"/root.name/"admission.json").exists()
    assert not (root/"run/gdn_sglang/qualification/qualified.json").exists()
    assert not any((root/"run/gdn_sglang/endpoints/formal").glob("*/2/*/start.json"))
    for n,data in targets.items():
        path = root/n
        if path.exists():
            assert digest(path.read_bytes()) in {original["files"].get(n), digest(data)}, path
        atomic(path, data)
    assert all(digest((root/n).read_bytes()) == h for n,h in updated["files"].items())
    atomic(manifest, (json.dumps(updated,sort_keys=True)+"\n").encode())
    print(root.name, original["uuid"], digest(manifest.read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    with (HERE/"install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for root in args.roots:
            install(root)
