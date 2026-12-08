from pathlib import Path
import json
import sys

from verify import load, rows

root = Path(sys.argv[1])
block, config = sys.argv[2:]
done = rows(root, block, config)
path = root / "jobs" / f"{block}.json"
print(json.dumps([case for case in load(path) if case not in done]))
