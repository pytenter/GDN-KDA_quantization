"""Export JSON receipts for completed PRO timing points."""
from pathlib import Path
import json
import sys

root=Path(sys.argv[1]).resolve()
seen=set()
for folder in [root/"results",root/"attempts"]:
    if not folder.exists():
        continue
    if folder.name=="results":
        paths=list(folder.glob("*.json"))+list(folder.glob("*.jsonl"))+list(folder.glob("*.csv"))
        paths+=list(folder.glob("report.md"))
    else:
        points=[]
        for verification in sorted(folder.glob("*/verified.json")):
            summary=json.loads(verification.read_bytes())
            if summary["status"]!="ok":
                continue
            owned=verification.parent
            assert (owned/"exit.code").read_text().strip()=="0"
            paths_here=sorted(owned.glob("m[0-9]*.json"))
            manifest=json.loads((owned/"manifest.json").read_bytes())
            assert len(paths_here)==len(manifest["groups"])
            points.extend(paths_here + [owned/"manifest.json",owned/"engine.json",
                                       owned/"states.json",verification,owned/"exit.code"])
        paths=points
    for f in paths:
        assert f.is_file()
        name=str(f.relative_to(root))
        if name not in seen:
            print(name)
            seen.add(name)
