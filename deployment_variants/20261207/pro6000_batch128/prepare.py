"""Assemble the frozen GDN and newly qualified KDA F runners."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("batch64_source", type=Path)
    parser.add_argument("kda_f_source", type=Path)
    args = parser.parse_args()
    source = args.out / "source"
    source.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "._*")
    shutil.copytree(HERE, source / HERE.name, ignore=ignore)
    for path in sorted(args.batch64_source.iterdir()):
        if path.is_dir():
            shutil.copytree(path, source / path.name, ignore=ignore)
    for name in ("pro6000_kda_batched_refresh", "pro6000_kda_f_optimized", "pro6000_kda_stage0_profile"):
        shutil.copytree(args.kda_f_source / name, source / name, ignore=ignore)
    for name in ("pro6000_batch64", "pro6000_vllm_lq", "pro6000_vllm_lq_fast_f"):
        for path in (args.kda_f_source / name).rglob("*.py"):
            if path.name.startswith("._"):
                continue
            frozen = source / path.relative_to(args.kda_f_source)
            if frozen.read_bytes() != path.read_bytes():
                raise ValueError(f"Recent GDN and KDA freezes disagree on {path.name}")
    check = source / "pro6000_kda_batched_refresh/shadow_replay.py"
    script = check.read_text()
    before = "    args=parser.parse_args()"
    assert script.count(before) == 1 and script.count("batch=64") == 2
    script = script.replace(before, '    parser.add_argument("--batch", type=int, default=64)\n' + before)
    check.write_text(script.replace("batch=64", "batch=args.batch"))
    validator = source / "pro6000_batch64/matrix.py"
    script = validator.read_text()
    expression = '4 if (model, strategy) == ("gdn", "F") else 1'
    assert script.count(expression) == 1
    validator.write_text(script.replace(expression, '4 if strategy == "F" else 1'))
    for path in source.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    (args.out / "sources.sha256").write_text("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(source)}\n"
        for path in sorted(source.rglob("*")) if path.is_file() and path.suffix in (".py", ".sh")
    ))


if __name__ == "__main__":
    main()
