"""Build a byte-verified copy of the existing KDA environment using matching public wheel members."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile

HOME_ROOT = Path("/srv/recurrent-assets")
ENV = HOME_ROOT / ".conda/envs/ling-sglang-aime26"
SITE = ENV / "lib/python3.11/site-packages"
RUNTIME_DIRS = [ENV / part for part in ("bin", "lib", "include", "share", "compiler_compat", "x86_64-conda-linux-gnu", "ssl")]
RUNTIME_DIRS += [HOME_ROOT / "src/sglang-v0.5.19/python", HOME_ROOT / "toolchains/ling-aime26-cuda-12.8"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index(work):
    groups = {}
    excluded = set()
    for dist in importlib.metadata.distributions(path=[str(SITE)]):
        members = []
        for member in dist.files or []:
            rel = str(member)
            if rel.startswith((".", "/")) or "__pycache__" in member.parts or ".." in member.parts:
                continue
            source = SITE / rel
            if source in excluded or source.is_symlink() or not source.is_file():
                continue
            size = source.stat().st_size
            if size < 3 << 20 or not member.hash or member.hash.mode != "sha256":
                continue
            have = sha256(source)
            want = base64.urlsafe_b64decode(member.hash.value + "==").hex()
            if have != want:
                continue
            members.append({"file": rel, "size": size, "sha256": have, "mode": source.stat().st_mode & 0o777})
            excluded.add(source)
        if members:
            groups[dist.metadata["Name"]] = {"version": dist.version, "members": members}
    (work / "wheel-index.json").write_text(json.dumps(groups, sort_keys=True))
    (work / "omit.txt").write_text("".join(str(p.relative_to(HOME_ROOT)) + "\n" for p in sorted(excluded)))
    print("verify from public wheel if identical:", len(excluded), sum(p.stat().st_size for p in excluded), flush=True)
    tar = subprocess.Popen(["tar", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=.git",
                            "--exclude=.pytest_cache", "-X", str(work / "omit.txt"), "-cf", "-",
                            *[str(p.relative_to(HOME_ROOT)) for p in RUNTIME_DIRS]], cwd=HOME_ROOT, stdout=subprocess.PIPE)
    try:
        with (work / "runtime-base.tgz.part").open("wb") as result:
            compressed = subprocess.run(["gzip", "-1"], stdin=tar.stdout, stdout=result)
        if tar.wait() or compressed.returncode:
            raise RuntimeError("runtime-base archive failed")
    finally:
        tar.stdout.close()
    (work / "runtime-base.tgz.part").replace(work / "runtime-base.tgz")
    (work / "runtime-base.sha256").write_text(sha256(work / "runtime-base.tgz") + "  runtime-base.tgz\n")


def compatible(filename):
    if not filename.endswith(".whl"):
        return False
    python, abi, platform = filename[:-4].rsplit("-", 3)[1:]
    versions = python.split(".")
    okay = "cp311" in versions or bool(set(versions) & {"py3", "py311"})
    if abi == "abi3":
        okay = okay or any(p.startswith("cp3") and p[2:].isdigit() and 36 <= int(p[2:]) <= 311 for p in versions)
    return okay and (platform == "any" or ("linux" in platform and "x86_64" in platform and "musl" not in platform))


def restore(name, group, cache):
    items = group["members"]
    missing = [m for m in items if not ((SITE / m["file"]).is_file()
               and (SITE / m["file"]).stat().st_size == m["size"] and sha256(SITE / m["file"]) == m["sha256"])]
    if not missing:
        return []
    try:
        url = "https://pypi.org/pypi/{}/{}/json".format(name, group["version"])
        with urllib.request.urlopen(url, timeout=20) as reply:
            info = json.load(reply)
        wheels = [w for w in info["urls"] if compatible(w["filename"])]
        if not wheels:
            raise ValueError("no corresponding public wheel")
        for w in wheels:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                pkg = Path(tmp) / w["filename"]
                path = w["url"].split("/packages/", 1)[-1]
                for u in ("https://mirrors.aliyun.com/pypi/packages/" + path, w["url"]):
                    ok = subprocess.run(["curl", "-fsSL", "--connect-timeout", "8", "--speed-limit", "8192",
                                         "--speed-time", "35", "--retry", "1", "-o", str(pkg), u],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if ok.returncode == 0 and sha256(pkg) == w["digests"]["sha256"]:
                        break
                else:
                    raise OSError("wheel download/checksum")
                with zipfile.ZipFile(pkg) as archive:
                    inside = set(archive.namelist())
                    for m in list(missing):
                        rel = m["file"]
                        possible = [rel] if rel in inside else [v for v in inside if v.endswith(".data/purelib/"+rel) or v.endswith(".data/platlib/"+rel)]
                        if len(possible) != 1 or archive.getinfo(possible[0]).file_size != m["size"]:
                            continue
                        dst = SITE / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        temp = dst.with_name(dst.name+".wheel-part")
                        with archive.open(possible[0]) as inp, temp.open("wb") as out:
                            shutil.copyfileobj(inp, out, length=1 << 20)
                        if sha256(temp) == m["sha256"]:
                            temp.chmod(m["mode"])
                            temp.replace(dst)
                            missing.remove(m)
                        else:
                            temp.unlink()
            if not missing:
                break
    except Exception as exc:
        print("original-file fallback", name, type(exc).__name__, str(exc)[:100], flush=True)
    print("verified wheel members", name, len(items)-len(missing), "/", len(items), flush=True)
    return [str((SITE / m["file"]).relative_to(HOME_ROOT)) for m in missing]


def fetch(work):
    data = json.loads((work / "wheel-index.json").read_bytes())
    cache = work / "wheel-tmp"
    cache.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as executor:
        jobs = [executor.submit(restore, name, g, cache) for name, g in
                sorted(data.items(), key=lambda row:-sum(m["size"] for m in row[1]["members"]))]
        miss = sorted(v for job in jobs for v in job.result())
    target = work / "missing-original.txt"
    temp = target.with_suffix(".part")
    temp.write_text("".join(row + "\n" for row in miss))
    temp.replace(target)
    print("remaining original files", len(miss), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["index", "fetch"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    (index if args.action == "index" else fetch)(args.directory.resolve())

