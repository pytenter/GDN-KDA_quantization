import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

manifest = json.loads(Path(sys.argv[1]).read_text())
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
mirrors = ["https://hf-mirror.com", "https://huggingface.co"]
prefix = f"/{manifest['repo']}/resolve/{manifest['revision']}/"

def valid(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest() == expected["sha256"]

def fetch(item):
    name, expected = item
    final = dest / name
    partial = final.with_name(final.name + ".part")
    if valid(final, expected):
        print(f"VERIFIED {name} {expected['size']}", flush=True)
        return True
    for attempt in range(8):
        if partial.exists() and partial.stat().st_size >= expected["size"]:
            if valid(partial, expected):
                os.replace(partial, final)
                print(f"VERIFIED {name} {expected['size']}", flush=True)
                return True
            os.replace(partial, partial.with_name(partial.name + ".bad"))
        url = mirrors[attempt % len(mirrors)] + prefix + name
        args = ["curl", "-fsSL", "--connect-timeout", "12", "--speed-time", "60",
                "--speed-limit", "4096", "--continue-at", "-", "--output",
                str(partial), url]
        result = subprocess.run(args, check=False)
        if valid(partial, expected):
            os.replace(partial, final)
            print(f"VERIFIED {name} {expected['size']}", flush=True)
            return True
        print(f"RETRY {name} {attempt + 1} {result.returncode}", flush=True)
        time.sleep(min(2 ** attempt, 20))
    return False

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    outcomes = list(pool.map(fetch, manifest["files"].items()))
sys.exit(0 if all(outcomes) else 1)
