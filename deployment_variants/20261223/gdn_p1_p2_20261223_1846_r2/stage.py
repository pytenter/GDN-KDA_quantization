"""Verify both release manifests and reconstruct the batch layout for offline analysis."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
ROOT = DEPLOY.parents[2]
RESULTS = ROOT / "results" / DEPLOY.name


def verify(file, expected):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {file}")


def manifest(base):
    files = []
    for row in (base / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(name)
        verify(base / rel, digest)
        files.append(rel)
    return files


def stage(dest):
    # Only the frozen public inputs are copied. No private model or prompt access.
    sources = manifest(DEPLOY)
    receipts = manifest(RESULTS)
    config = json.loads((RESULTS / "configuration.json").read_bytes())
    bindings = config["bindings"]
    adapter = json.loads((RESULTS / "ops/adapter_files.json").read_bytes())
    pending = {}
    for rel in sources:
        if rel.parts[0] in ("code", "GDN_P1_P2_4090"):
            pending[rel] = DEPLOY / rel
    for rel in receipts:
        pending[Path("sanitized") / rel] = RESULTS / rel
    for name, digest in bindings.items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(name)
        if rel.parts[0] == "repo":
            pending[rel] = DEPLOY / "BASE" if name == "repo/BASE" else ROOT / rel.relative_to("repo")
        if rel in pending:
            verify(pending[rel], digest)
        elif rel.parts[0] != "deploy" and name not in (
            "GDN_P1_P2_4090/CHECKSUMS.sha256",
            "GDN_P1_P2_4090/GDN_P1_P2_4090_Codex.md",
        ):
            raise ValueError(f"Missing frozen input {name}")
    for name, digest in adapter.items():
        verify(pending[Path(name)], digest)
    dest.mkdir(parents=True, exist_ok=False)
    for rel, src in pending.items():
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    print(f"Verified both manifests and staged {len(pending)} files in {dest}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -B stage.py NEW_DIRECTORY")
    stage(Path(sys.argv[1]))
