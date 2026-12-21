"""Stage the Ling code and previously published fixed inputs in a fresh workspace."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def entries():
    seen = set()
    manifest = json.loads((BASE / "public_inputs.json").read_text())
    for destination, entry in sorted(manifest.items()):
        rel = Path(destination)
        source = (ROOT / entry["path"]).resolve(strict=True)
        if not source.is_relative_to(ROOT) or not source.is_file():
            raise ValueError(entry["path"])
        if len(rel.parts) != 3 or rel.parts[1] != "fixed" or rel.is_absolute() or ".." in rel.parts:
            raise ValueError(destination)
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha"]:
            raise ValueError(f"Reference digest mismatch for {source.name}")
        if rel in seen or (BASE / rel).exists():
            raise ValueError(f"Unexpected existing destination {destination}")
        seen.add(rel)
        yield source, rel


def sources():
    for line in (BASE / "deploy.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
            raise ValueError(name)
        source = (BASE / rel).resolve(strict=True)
        if not source.is_relative_to(BASE) or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Deployment digest mismatch for {name}")
        yield source, rel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="New directory outside the repository. Omit to validate only.")
    opts = ap.parse_args()
    links = list(entries())
    code = list(sources())
    print("Verified", len(code), "deployment files")
    print("Verified", len(links), "fixed input references")
    if opts.out is None:
        return
    dest = opts.out.resolve()
    if dest.is_relative_to(ROOT):
        ap.error("Keep the Git tree unmodified by choosing a directory outside it")
    dest.mkdir(mode=0o700, exist_ok=False)
    for source, rel in code + links:
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError(f"Duplicate staged path {rel}")
        shutil.copy(source, path)
    print("Prepared the four December 20 variants in", dest)


if __name__ == "__main__":
    main()
