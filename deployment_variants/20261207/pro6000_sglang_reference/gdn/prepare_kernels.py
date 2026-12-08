"""Build private copies of the deployed SGLang kernels with head-indexed address loads."""
import argparse
import ast
import hashlib
from pathlib import Path


import os
from budget import STRIDE

HEAD_STRIDE = STRIDE * int(os.environ["PRO_BATCH"])
SOURCES = {
    "decode": ("99831aad0e3daccb0d175dc1867e8cc8510b0c4fa35eead1729c8ed66d44087b",
               ("_fwd_kernel_stage1", "_fwd_grouped_kernel_stage1", "_lean_attention_decode_kernel"),
               "kv_indices + cur_batch_kv_start_idx + offs_n"),
    "extend": ("e2fccdf260dfc15185c0418ed7b58beb97ca4ea724968a12a44f53b385ce8f83",
               ("_fwd_kernel", "_fwd_kernel_unified"),
               "kv_indices + cur_seq_kv_start_idx + start_n + offs_n"),
}


def build(source_dir, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for kind, (digest, kernels, expression) in SOURCES.items():
        source = (source_dir / f"{kind}_attention.py").read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Unrecognized upstream {kind} kernel")
        lines = source.decode().splitlines(keepends=True)
        functions = {fn.name: fn for fn in ast.parse(source).body if isinstance(fn, ast.FunctionDef)}
        for name in kernels:
            fn = functions[name]
            body = "".join(lines[fn.lineno - 1:fn.end_lineno])
            assert body.count(expression) == 1 and "cur_kv_head =" in body
            changed = expression.replace("kv_indices", f"kv_indices + cur_kv_head * {HEAD_STRIDE}", 1)
            lines[fn.lineno - 1:fn.end_lineno] = body.replace(expression, changed).splitlines(keepends=True)
        text = "".join(lines)
        ast.parse(text)
        output = destination / f"gdn_indexed_{kind}.py"
        output.write_text(text)
        print(output.name, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.source, args.destination)
