"""Place one verified Qwen checkpoint on the rental system volume for both cards."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote

OPS = Path("/srv/recurrent-rental/gdn-handoff")
MODEL = Path("/root/gdn-qwen/Qwen3.5-9B")
ALIAS = Path("/srv/recurrent-assets/zypan_ling_dist/models/Qwen3.5-9B")
REGISTRIES = ("https://modelscope.cn/models/Qwen/Qwen3.5-9B/resolve/master/",
              "https://hf-mirror.com/Qwen/Qwen3.5-9B/resolve/main/")


def matches(path, rec):
    if not path.is_file() or path.stat().st_size != rec["bytes"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest() == rec["sha256"]


def obtain(item):
    name, rec = item
    assert Path(name).name == name
    dst = MODEL / name
    if matches(dst, rec):
        return
    if dst.exists():
        raise ValueError(f"existing checkpoint file differs: {dst}")
    if not name.endswith(".safetensors"):
        raise FileNotFoundError(f"original checkpoint metadata not staged: {name}")
    tmp = MODEL / (name + ".part")
    for url in REGISTRIES:
        for attempt in range(2):
            subprocess.run(["curl", "--fail", "-LsS", "--connect-timeout", "15", "--speed-time", "50",
                            "--speed-limit", "65536", "--retry", "2", "-C", "-", "-o", str(tmp), url + quote(name)])
            if matches(tmp, rec):
                tmp.rename(dst)
                print("SHA256 verified", name, rec["bytes"], flush=True)
                return
            if tmp.exists() and tmp.stat().st_size >= rec["bytes"]:
                tmp.unlink()
    raise RuntimeError(f"verified copy still required for {name}")


def main():
    MODEL.mkdir(parents=True, exist_ok=True)
    assert MODEL.stat().st_dev != OPS.stat().st_dev
    with (OPS / "weight-transfer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items = json.loads((OPS / "qwen-files.json").read_bytes())
        needed = sum(r["bytes"] - min(r["bytes"], max(
            ((MODEL / (n + suffix)).stat().st_size if (MODEL / (n + suffix)).exists() else 0)
            for suffix in ("", ".part"))) for n, r in items.items())
        if shutil.disk_usage(MODEL).free < needed + (2 << 30):
            raise RuntimeError("system volume cannot hold the verified model and its workspace")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(obtain, items.items()))
        ALIAS.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(ALIAS):
            ALIAS.symlink_to(MODEL, target_is_directory=True)
        assert ALIAS.resolve(strict=True) == MODEL
        receipt = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), files=items,
                       bytes=sum(r["bytes"] for r in items.values()), model=str(MODEL), alias=str(ALIAS))
        tmp = OPS / "weights-verified.tmp"
        tmp.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        tmp.replace(OPS / "weights-verified.json")


if __name__ == "__main__":
    main()

