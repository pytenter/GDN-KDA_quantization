"""Stream evidence from completed attempts in the current benchmark directory."""
import json
from pathlib import Path
import sys
import tarfile

with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    for arm in ("qual-F","FP_AR","DIRECT_AR","DIRECT_F"):
        pointer=Path("attempts")/f"{arm}.current"
        if not pointer.is_file():
            continue
        attempt=Path(pointer.read_text().strip())
        code=attempt/"exit.code"
        if not code.is_file() or code.read_text().strip()!="0":
            continue
        manifest=json.loads((attempt/"manifest.json").read_text())
        names=["exit.code","manifest.json","route.json","physical.json","gate.json","actual-commits.json",
               "prefix-branches.json","draft-cache.json","priming/settings.json"]
        for key in manifest["sample_ids"]:
            names.append(f"{key}/result.json")
            if arm=="qual-F":
                names.extend((f"{key}/refresh.json",f"{key}/read-ruler-prefill-last.json",
                              f"{key}/verification-rounds.jsonl"))
        for name in names:
            path=attempt/name
            if path.is_file():
                archive.add(path, arcname=f"{arm}/{name}")
