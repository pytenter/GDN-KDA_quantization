"""Export result and qualification evidence from closed attempts."""

from pathlib import Path
import json
import sys
import tarfile


with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    for name in ("fixed_prompts.json","qualification.json","owner.log"):
        path = Path(name)
        if path.is_file():
            archive.add(path, arcname=name)
    for label in ("audit-original","audit-kvonly","formal-original","formal-kvonly"):
        pointer = Path(label) / "attempts/DIRECT_F.current"
        if not pointer.is_file():
            continue
        attempt = Path(pointer.read_text().strip())
        code = attempt / "exit.code"
        if not code.is_file() or code.read_text().strip() != "0":
            continue
        manifest = json.loads((attempt/"manifest.json").read_text())
        paths = ["exit.code","manifest.json","route.json"]
        for name in manifest["sample_ids"]:
            paths.append(f"{name}/result.json")
            if label.startswith("audit"):
                paths.append(f"{name}/kvonly-audit.json")
        for name in paths:
            archive.add(attempt / name, arcname=f"{label}/{name}")
