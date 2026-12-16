"""Verify only the three source releases, without importing their GPU dependencies."""
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
groups = {"gdn_mtp_oracle_lock", "gdn_mtp_stop_value", "gdn_mtp_hidden_probe"}
checked = set()
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    path = root / name
    if name in checked or not path.resolve().is_relative_to(root) or Path(name).parts[0] not in groups:
        raise ValueError(f"Invalid or duplicate path {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {name}")
    if path.suffix == ".py":
        compile(data, name, "exec")
    elif path.suffix == ".sh":
        subprocess.run(["bash", "-n", path], check=True)
    elif path.suffix == ".json":
        json.loads(data)
    checked.add(name)
if {Path(n).parts[0] for n in checked} != groups:
    raise ValueError("Incomplete release")
print(f"Verified {len(checked)} files across {len(groups)} studies.")
