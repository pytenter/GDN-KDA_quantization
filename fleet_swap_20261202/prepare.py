"""Install isolated production copies with recorded, strictly limited host-routing substitutions."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

B = Path("/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128")
A = Path("/srv/recurrent-assets/experiments/QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1/releases/METADATA_FIX_V2")
R = Path("/srv/recurrent-rental/gdn-handoff")
K0 = B / "cohorts/kda_176k_fleet_4090_0"
LEG = B / "cohorts/kda_176k"
LG0 = "ea000001-0000-4000-8000-000000000001"
LG1 = "ea000002-0000-4000-8000-000000000002"
RG = ("ea000003-0000-4000-8000-000000000003", "ea000004-0000-4000-8000-000000000004")
GPROTO = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
KPROTO = "a8aa9173384e41c0ebff7901aa633f34a37f309fc24eeba95dfebe0bd8903665"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    val = (json.dumps(d, sort_keys=True) + "\n").encode()
    if p.is_file():
        assert p.read_bytes() == val, p
        return
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(val)
    tmp.replace(p)


def sub(p, changes):
    data = p.read_text()
    for a,b in changes:
        assert data.count(a) == 1, (p,a)
        data = data.replace(a,b,1)
    p.write_text(data)


def pack():
    out = B / "run/fleet_swap_20261202/inputs"
    out.mkdir(parents=True, exist_ok=True)
    names = "study.py score.py generate.py models.py plans.py mixed.py ling_bench.py endpoint_protocol.py gdn_fast_state.py gdn_real_audit.py gdn_speed_fixture.py gdn_kernel_check.py gdn_sglang.py gdn_sglang.sh run.sh".split()
    names += ["gdn_cuda_graph/"+f for f in ("entry.patch","gdn_graph.py","gdn_sglang_graph.py")]
    names += ["run/gdn_sglang/continuation_20261129/continue_formal.py"]
    names += ["run/gdn/"+p for p in ("endpoint_protocol.json","checkpoint_manifest.json","fit/masks_frozen.json","replay/complete.json","fixed/complete.json","qualification/real_model.json")]
    names += [str(p.relative_to(B)) for p in (B/"run/gdn/fit").glob("layer_*.pt")]
    names += [str(p.relative_to(B)) for p in (B/"run/gdn_sglang/qualification").glob("hf*") if p.is_file()]
    names += ["run/gdn_sglang/endpoints/formal/aime26_01/1/FP/"+f for f in ("result.json","validated.json")]
    assert sha(B/"run/gdn/endpoint_protocol.json") == GPROTO
    assert sha(A/"source/official_sampler.py") == "989366767c5a4b06175550c44fdccf29b1e91451114f8d0b0d41345738ed479e"
    files = {"template/"+n:B/n for n in names}
    files["external/official_sampler.py"] = A/"source/official_sampler.py"
    index = {k:sha(v) for k,v in files.items()}
    write(out/"files.json", index)
    if not (out/"gdn-inputs.tgz").exists():
        with tarfile.open(out/"gdn-inputs.partial", "w:gz", compresslevel=2, dereference=True) as tar:
            for n,p in sorted(files.items()):
                tar.add(p, arcname=n, recursive=False)
            tar.add(out/"files.json", arcname="files.json")
        (out/"gdn-inputs.partial").rename(out/"gdn-inputs.tgz")
    print(sha(out/"gdn-inputs.tgz"), (out/"gdn-inputs.tgz").stat().st_size, flush=True)


def verify_deployed(dst):
    dep = read(dst/"deployment.json")
    for n,d in dep["files"].items():
        assert sha(dst/n) == d, str(dst/n)
    return dep


def gdn():
    index = read(R/"inputs/files.json")
    for n,d in index.items():
        assert sha(R/"inputs"/n) == d
    sampler = A/"source/official_sampler.py"
    sampler.parent.mkdir(parents=True,exist_ok=True)
    if not sampler.exists():
        shutil.copy2(R/"inputs/external/official_sampler.py", sampler)
    assert sha(sampler) == index["external/official_sampler.py"]
    for i, uuid in enumerate(RG):
        dst = R/f"slot{i}"
        if dst.exists():
            assert verify_deployed(dst)["uuid"] == "GPU-"+uuid
            continue
        with tempfile.TemporaryDirectory(dir=R) as tmp:
            stage = Path(tmp)/"slot"
            shutil.copytree(R/"inputs/template",stage)
            # Device and port are transport parameters. Retain the port and options for the
            # matching eager/graph pair and pin the entire physical device UUID on each route.
            for n in ("gdn_sglang.py","gdn_cuda_graph/gdn_sglang_graph.py"):
                sub(stage/n, [('"ea000001" in str(torch.cuda.get_device_properties(0).uuid)',
                               f'str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == "{uuid}"'),
                              ('"--port","32518"',f'"--port","{32518+i*100}"')])
            sub(stage/"gdn_kernel_check.py", [('"ea000001" in str(torch.cuda.get_device_properties(0).uuid)',
                   f'str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == "{uuid}"')])
            sub(stage/"gdn_sglang.sh",[("GPU-"+LG0,"GPU-"+uuid)])
            sub(stage/"run.sh", [("GPU-"+LG0,"GPU-"+uuid),
                ("/srv/recurrent-assets/experiments/QWEN_GDN_BUTTERFLY_H_I_OUTLIER_AIME26_20261103_V1/runtime/python_env/bin/python",
                 "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python")])
            # Original common only configures historical host paths. Rental re-decodes with
            # its offline checkpoint, then Ling independently re-decodes and compares the entire score file.
            sub(stage/"score.py",[("        import common","        pass  # The rental uses the deployed offline tokenizer.")])
            names = [n[len("template/"):] for n in index if n.startswith("template/")]
            hashes={n:sha(stage/n) for n in names}
            write(stage/"deployment.json",dict(uuid="GPU-"+uuid, protocol=GPROTO, files=hashes,
                  changed={n:{"old":index["template/"+n],"new":h} for n,h in hashes.items() if h!=index["template/"+n]}))
            stage.rename(dst)


def kda():
    if K0.exists():
        assert verify_deployed(K0)["uuid"] == "GPU-"+LG0
        return
    cert = read(LEG/"build.json")
    names = list(cert["source_sha256"])
    assert all(sha(LEG/n) == h for n,h in cert["source_sha256"].items())
    for n in ("build.json","parent_256k_protocol.json","timing_reference_256k/validated.json","timing_reference_256k/result.json"):
        names.append(n)
    names += ["run/kda/"+n for n in ("checkpoint_manifest.json","endpoint_protocol.json","qualification/real_model.json",
                                     "replay/complete.json","fixed/complete.json","fit/masks_frozen.json")]
    names += [str(p.relative_to(LEG)) for pattern in ("run/kda/reference/*.json","run/kda/fit/layer_*.pt","run/kda/endpoints/smoke/*/*/*/result.json",
                                                     "run/kda/endpoints/smoke/*/*/*/validated.json") for p in LEG.glob(pattern)]
    assert sha(LEG/"run/kda/endpoint_protocol.json")==KPROTO
    with tempfile.TemporaryDirectory(dir=K0.parent) as tmp:
        stage=Path(tmp)/"cohort"
        for n in names:
            target=stage/n
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(LEG/n,target)
        for n in ("kda_kernel_check.py","kda_fused_audit.py","ling_bench.py","run.sh","kda_fused.sh"):
            changes=[(LG1,LG0)]
            if n=="ling_bench.py":
                changes.append(('"--port","32478"','"--port","32878"'))
            sub(stage/n,changes)
        ids={n:sha(stage/n) for n in names}
        write(stage/"deployment.json",dict(uuid="GPU-"+LG0, protocol=KPROTO, files=ids,
              changed={n:{"old":sha(LEG/n),"new":ids[n]} for n in names if sha(LEG/n)!=ids[n]}))
        stage.rename(K0)


if __name__=="__main__":
    {"pack":pack,"install-gdn":gdn,"prepare-kda":kda}[sys.argv[1]]()

