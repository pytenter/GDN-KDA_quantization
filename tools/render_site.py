"""Render the published site placeholders into a new, independent source tree."""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from uuid import UUID


def substitutions(example, values):
    if values.keys() != example.keys():
        raise ValueError("The site file must have exactly the keys in config/site.example.json")
    pairs = {}
    for name, old in example.items():
        new = values[name]
        if not isinstance(new, str) or not new:
            raise ValueError(f"Expected a nonempty string for {name}")
        if "_gpu" in name:
            if str(UUID(new)) != new:
                raise ValueError(f"{name} must be a lowercase UUID without the GPU- prefix")
            pairs[old[:8]] = new[:8]
        elif name.endswith("_root"):
            if not re.fullmatch(r"/[A-Za-z0-9_.\-/]+", new):
                raise ValueError(f"{name} must be an absolute deployment path without spaces")
        elif name.endswith("_ssh"):
            if not re.fullmatch(r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*", new):
                raise ValueError(f"Invalid SSH destination for {name}")
        pairs[old] = new
    gpu_prefixes = [values[k][:8] for k in example if "_gpu" in k]
    if len(gpu_prefixes) != len(set(gpu_prefixes)):
        raise ValueError("The GPU UUID prefixes must distinguish the devices")
    return pairs


def replace_text(text, pairs):
    rules = []
    for key in sorted(pairs, key=len, reverse=True):
        literal = re.escape(key)
        if re.fullmatch(r"[0-9a-f]{8}", key):
            literal = r"(?<![0-9a-fA-F])" + literal + r"(?![0-9a-fA-F])"
        rules.append(literal)
    return re.sub("|".join(rules), lambda match: pairs[match.group()], text)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site", type=Path, help="filled copy of config/site.example.json")
    cli.add_argument("destination", type=Path, help="new directory outside the source checkout")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = args.destination.resolve()
    if dest == root or root in dest.parents:
        cli.error("choose a new directory outside the source checkout")
    example = json.loads((root / "config/site.example.json").read_text())
    pairs = substitutions(example, json.loads(args.site.read_text()))
    listing = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    dest.mkdir(parents=True, exist_ok=False)
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        relative = Path(entry.decode())
        src, out = root / relative, dest / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in {".py", ".sh", ".cu", ".cpp", ".patch"} and relative.parts[0] != "tools":
            out.write_bytes(replace_text(src.read_bytes().decode(), pairs).encode())
            shutil.copymode(src, out)
        else:
            shutil.copy2(src, out)


if __name__ == "__main__":
    main()
