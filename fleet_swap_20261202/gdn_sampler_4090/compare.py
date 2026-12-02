"""Compare raw generator draws and actual held-out sampler outputs independently of AIME answers."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

import torch


def sha(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def hardware():
    path = next(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "/libcudart.so" in line)
    lib = ctypes.CDLL(path)
    result = []
    for argument in (16, 39):
        value = ctypes.c_int()
        assert lib.cudaDeviceGetAttribute(ctypes.byref(value), argument, 0) == 0
        result.append(value.value)
    return result


def measure(root, implementation):
    sys.path.insert(0, str(root))
    import gdn_speed_fixture as fixture

    native = implementation == "native"
    if not native:
        import qwen_rng
        qwen_rng.bind(fixture)
    device = torch.cuda.get_device_properties(0)
    shape = hardware()
    assert shape == ([128,1536] if native else [80,1536])
    vocab = 248320
    raw, draws = {}, {}
    empty = torch.empty((1, vocab), dtype=torch.float32, device="cuda")
    for seed in (1,2):
        g = torch.Generator(device="cuda").manual_seed(seed)
        for offset in (0,4,64,252,4096,327676):
            g.set_offset(offset)
            values = (torch.empty_like(empty).exponential_(1, generator=g) if native else qwen_rng.noise_like(empty, g))
            assert g.get_offset() == offset+4
            raw[f"{seed}/{offset}"] = sha(values)
        for label in ("FP","H8","H_col_16","H_row_c_16","DAMP16"):
            logits = torch.load(fixture.DEST/("hf_"+label+".pt"), weights_only=True, map_location="cuda")
            sampler = fixture.official()
            warpers = sampler.build_warpers()
            seen = torch.zeros_like(empty, dtype=torch.bool)
            g.manual_seed(seed)
            row = []
            for scores in logits:
                token, survivors = sampler.sample_next(warpers, scores.view(1,-1), seen, g)
                row.append([token.item(),survivors,g.get_offset()])
                seen.scatter_(1,token,True)
            draws[f"{seed}/{label}"] = row
    original = json.loads((fixture.DEST/"hf_speed.json").read_bytes())["sampler_fixture"]
    synthetic = fixture.sampler_test()
    assert synthetic == original
    return dict(noise=raw, sampler=draws, synthetic=synthetic, uuid=str(device.uuid),
                device=device.name, launch_properties=shape, torch=torch.__version__, pid=os.getpid())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("implementation", choices=("native","compatible"))
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    result = measure(args.root, args.implementation)
    if args.implementation == "compatible":
        import qwen_rng
        result["implementation_files"] = qwen_rng.identity()["source_sha256"]
    if args.reference:
        expected = json.loads(args.reference.read_bytes())
        for key in ("noise","sampler","synthetic"):
            assert result[key] == expected[key], (key, [k for k in result[key] if result[key][k]!=expected[key][k]] if isinstance(result[key],dict) else "token sequence")
        result["reference_sha256"] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, sort_keys=True)+"\n")
    print(result["device"], len(result["noise"]), sum(len(v) for v in result["sampler"].values()), len(result["synthetic"]), flush=True)
