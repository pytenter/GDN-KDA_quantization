"""Exchange only the rental's checkpoint shards after central result and recovery verification."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

BASE = Path("/srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128")
LOPS = BASE / "run/fleet_swap_20261202/storage"
Z = Path("/srv/recurrent-rental/kda-176k-20261201")
OPS = Path("/srv/recurrent-rental/gdn-handoff")
OLD = Z / "assets/models/Ling-3.0-tiny"
STAGE = Path("/root/gdn-qwen/Qwen3.5-9B")
FINAL = Path("/srv/recurrent-rental/models/Qwen3.5-9B")
ALIAS = Path("/srv/recurrent-assets/zypan_ling_dist/models/Qwen3.5-9B")
SDS = ("slot0", "slot1")
LEGACY = BASE / "cohorts/kda_176k"
EXT = BASE / "cohorts/kda_176k_canonical60"
HOST = "kda-rental.example.invalid:"
SSH = BASE / "run/kda_rental_20261201/transport_keys/ssh-transfer"
MANIFEST = "kda-published.json"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, sort_keys=True) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == raw, path
        return
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def valid_shards(model):
    weights = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    assert weights == {f"model-{i:05d}-of-00032.safetensors" for i in range(32)}
    return sorted(weights)


def source():
    model = Path("/srv/recurrent-assets/models/Ling-3.0-tiny")
    contract = read(LEGACY / "run/kda/checkpoint_manifest.json")["checked_files"]
    rows = {}
    for n in valid_shards(model):
        p = model / n
        digest = sha(p)
        assert digest == contract[n], p
        rows[n] = dict(sha256=digest, bytes=p.stat().st_size)
    save(LOPS / "ling-source.json", dict(host=os.uname().nodename, root=str(model), files=rows))


def rental_results():
    for name in SDS:
        marker = OPS / "drain" / name / "complete.json"
        assert len(read(marker)["receipts"]) == 9
    keys = {}
    for stage, base in (("legacy", Z), ("canonical60", Z / "canonical60")):
        for name in SDS:
            form = base / name / "run/kda/endpoints/formal"
            for start in form.glob("*/*/*/start.json"):
                case = start.parent
                valid, score = case / "validated.json", case / "score.json"
                rh = sha(case / "result.json")
                assert read(valid)["sha256"] == read(score)["result_sha256"] == rh
                rel = str(case.relative_to(form))
                assert rel not in keys
                keys[rel] = dict(stage=stage, slot=name, result=rh, score=sha(score))
    assert keys
    for name, stage, q in (("slot0","canonical60",9),("slot1","legacy",29)):
        last = read(OPS / "drain" / name / "complete.json")["receipts"]
        for m, rec in last.items():
            item = keys[f"aime26_{q:02}/1/{m}"]
            assert (item["slot"],item["stage"],item["result"]) == (name,stage,rec["result_sha256"])
    out = Z / "transport/out/fleet-swap" / MANIFEST
    save(out, dict(results=keys))
    return out


def xfer(src, dst):
    return subprocess.call(["rsync", "-rt", "--timeout=120", "-e", str(SSH), str(src), str(dst)]) == 0


def ack():
    source()
    local = LOPS / MANIFEST
    while not local.exists():
        if xfer(HOST+"out/fleet-swap/"+MANIFEST, local):
            break
        time.sleep(30)
    rows = read(local)["results"]
    while True:
        missing = []
        for rel, row in rows.items():
            dest = (LEGACY if row["stage"] == "legacy" else EXT) / "run/kda/endpoints/formal" / rel
            if not (dest / "score.json").is_file():
                missing.append(rel)
                continue
            assert sha(dest / "score.json") == row["score"]
            assert read(dest / "validated.json")["sha256"] == sha(dest / "result.json") == row["result"]
        if not missing:
            break
        print("waiting for central imports", len(missing), flush=True)
        time.sleep(25)
    receipt = LOPS / "ack/verified.json"
    save(receipt, dict(results_sha256=sha(local), count=len(rows), source=read(LOPS / "ling-source.json")))
    while not xfer(str(receipt.parent)+"/",HOST+"control/fleet-swap/"):
        time.sleep(30)


def exchange():
    complete = OPS / "storage-complete.json"
    if complete.exists():
        assert ALIAS.resolve(strict=True) == FINAL
        return
    while not all((OPS / "drain" / s / "complete.json").is_file() for s in SDS):
        time.sleep(10)
    published = rental_results()
    ack = Z / "transport/control/fleet-swap/verified.json"
    while not (ack.is_file() and (OPS / "weights-verified.json").is_file()):
        time.sleep(10)
    receipt = read(ack)
    assert receipt["results_sha256"] == sha(published) and receipt["count"] == len(read(published)["results"])
    qfiles = read(OPS / "weights-verified.json")["files"]
    lfiles = receipt["source"]["files"]
    assert sorted(lfiles) == valid_shards(OLD)
    rental_manifest = read(Z / "ops/model_manifest.json")
    for n, rec in lfiles.items():
        assert rec["sha256"] == rental_manifest[n]["sha256"] and rec["bytes"] == rental_manifest[n]["size"]
    assert OLD.resolve(strict=True) == OLD and STAGE.stat().st_dev != OLD.stat().st_dev
    for n, rec in qfiles.items():
        assert Path(n).name == n
        assert (STAGE/n).is_file() or (FINAL/n).is_file()
        assert sha((STAGE/n) if (STAGE/n).is_file() else (FINAL/n)) == rec["sha256"]
    missing_bytes = sum(r["bytes"] for n, r in qfiles.items() if not (FINAL/n).is_file())
    reclaimable = sum((OLD/n).stat().st_size for n in lfiles if (OLD/n).is_file() and (OLD/n).stat().st_nlink == 1)
    available = shutil.disk_usage(OLD).free
    if available + reclaimable < missing_bytes + (2 << 30):
        raise RuntimeError("data volume lacks room for the verified Qwen checkpoint plus active result writes")
    # These files all have the verified independent source on Ling. Resume safely after any partial deletion.
    old_manifest = OPS / "rental-ling-shards.json"
    if not old_manifest.exists():
        for n, rec in lfiles.items():
            obj = OLD / n
            assert obj.is_file() and not obj.is_symlink() and sha(obj) == rec["sha256"], str(obj)
        save(old_manifest, lfiles)
    assert read(old_manifest) == lfiles
    for n in valid_shards(OLD):
        obj = OLD / n
        if obj.exists():
            assert obj.is_file() and not obj.is_symlink() and obj.stat().st_size == lfiles[n]["bytes"]
            assert sha(obj) == lfiles[n]["sha256"], n
            obj.unlink()
    FINAL.mkdir(parents=True, exist_ok=True)
    assert FINAL.stat().st_dev == OLD.stat().st_dev
    for n, rec in qfiles.items():
        dst = FINAL / n
        if not dst.is_file():
            tmp = FINAL / (n + ".copying")
            shutil.copyfile(STAGE/n, tmp)
            assert sha(tmp) == rec["sha256"], n
            tmp.replace(dst)
        assert sha(dst) == rec["sha256"]
    assert ALIAS.is_symlink() and ALIAS.resolve(strict=True) in (STAGE,FINAL)
    if ALIAS.resolve(strict=True) != FINAL:
        link = ALIAS.with_name(ALIAS.name + ".new-placement")
        if not os.path.lexists(link):
            link.symlink_to(FINAL, target_is_directory=True)
        assert link.is_symlink() and link.resolve(strict=True) == FINAL
        os.replace(link, ALIAS)
    # All readers opening the stable checkpoint name now see the data volume.
    for n in qfiles:
        if (STAGE/n).exists():
            (STAGE/n).unlink()
    save(complete, dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), central_source=receipt["source"]["root"],
                        result_count=receipt["count"], results_sha256=sha(published), data_checkpoint=str(FINAL),
                        stable_alias=str(ALIAS), qwen_bytes=sum(r["bytes"] for r in qfiles.values()),
                        removed_bytes=sum(r["bytes"] for r in lfiles.values()), removed=sorted(lfiles),
                        data_free_bytes=shutil.disk_usage(FINAL).free))


if __name__ == "__main__":
    action = sys.argv[1]
    ops = LOPS if action == "ack" else OPS
    ops.mkdir(parents=True, exist_ok=True)
    with (ops / ("storage-" + action + ".lock")).open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"ack": ack, "exchange": exchange}[action]()

