"""Bind the audited FP-only worker to its approved logical LiveCodeBench shard."""

from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys


def load_original():
    source = Path(os.environ["TABLE1_FP_SOURCE"])
    sys.path.insert(0,str(source))
    spec=spec_from_file_location("table1_original_lcb",source/"runner.py")
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind_kda():
    import torch
    from hashlib import sha256
    import run_common

    def setup():
        target = run_common.load(run_common.BASE/"ops/models-ready.json")
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
        assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==gpu
        proof=run_common.load(run_common.BASE/"ops/fp-only-target-verified.json")
        assert (proof["path"],proof["verified_shards"])==(target["target"],32)
        assert run_common.digest(Path(target["target"])/"model.safetensors.index.json")==(
            "84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        sources={name:run_common.digest(run_common.ROOT/"source"/name)
                 for name in ("archive.py","records.py","run_common.py","ordinary.py")}
        source_sha=sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
        return run_common.verified_protocol(),target,sources,source_sha

    def common_args():
        path=run_common.BASE/"ops/historical-fp-runtime-a.json"
        return list(run_common.load(path)["args"]),run_common.digest(path)

    run_common.setup=setup
    run_common.common_args=common_args


def main():
    original = load_original()
    model = os.environ["BENCH_MODEL"]
    assert os.environ["BENCH_TASK"]=="lcb" and os.environ["BENCH_MODE"]=="1"
    scope=original.read(Path(os.environ["TABLE1_FP_SCOPE"]))
    assert (scope["model"],scope["configuration"],scope["logical_site"],scope["gpu_uuid"])==(
        model,1,os.environ["BENCH_SITE"],os.environ["CUDA_VISIBLE_DEVICES"])
    initial=original.Run.__init__

    def init(run):
        initial(run)
        assert original.digest(run.prepared)==scope["prepared_sha256"]
        cases={c["id"]:c for c in run.cases}
        assert len(scope["cases"])==len(set(scope["cases"]))
        assert set(scope["cases"])<=cases.keys()
        run.cases=[cases[key] for key in scope["cases"]]

    original.Run.__init__=init
    if model=="kda":
        bind_kda()
    original.main()


if __name__=="__main__":
    main()
