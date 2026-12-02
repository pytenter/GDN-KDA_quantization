"""Start the admitted rental slot on its assigned second seed while Ling finishes seed one."""
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time

from gdn_return import BASE, L, REMOTE, SSH, qualify
from prepare import B, GPROTO, read, sha, write


def proc(pid):
    root = Path("/proc") / str(pid)
    assert root.stat().st_uid == os.getuid()
    stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
    argv = (root / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    assert stat[0] != "Z" and argv
    return root, stat, argv


def running_seed_one(plan):
    drain = L / "drain/gdn"
    armed = read(drain / "armed.json")
    owner, stat, argv = proc(armed["pid"])
    # finish_question() changes the drain process's working directory to the study root.
    assert argv[1:] == ["-Bu", "drain.py", "gdn"] and (owner/"cwd").resolve() == B
    sources = {"drain.py":"af1726555eab8d54c4f07c93967e7518a48c76bf281195223766d5112a1666e5",
               "gdn_boundary.py":"0f917923b8db42b353986c5e6c99e7972ac4761026c49ff28a701a5532db430a"}
    assert all(sha(B/"fleet_swap_20261202"/name) == digest for name,digest in sources.items())
    fence = BASE/"endpoints/formal/aime26_01/2/H8"
    assert (armed["current"], armed["seed"], armed["future"]) == (30, 1, str(fence))
    assert armed["methods"] == plan["methods"]
    assert not any((BASE/"endpoints/formal").glob("*/2/*/start.json"))
    locks = [drain/"manager.lock", fence/"worker.lock", B/"run/gdn_cuda_graph/handover/manager.lock", B/"run/gdn.gpu.lock"]
    lock_ids = set()
    for line in Path("/proc/locks").read_text().splitlines():
        row = line.split()
        if len(row) >= 6 and row[1:5] == ["FLOCK","ADVISORY","WRITE",str(armed["pid"])]:
            major, minor, inode = row[5].split(":")
            lock_ids.add((int(major,16),int(minor,16),int(inode)))
    for path in locks:
        st = path.stat()
        assert (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino) in lock_ids, path
    worker = read(B/"run/gdn_cuda_graph/handover/worker.json")
    child, cstat, cmd = proc(worker["pid"])
    runner = str(B/"gdn_cuda_graph/gdn_sglang_graph.py")
    assert cstat[19] == worker["ticks"] and int(cstat[1]) == armed["pid"]
    assert cmd[cmd.index(runner)+1:] == ["formal",*worker["args"]]
    assert worker["args"][:5] == ["--seeds","1","--questions","30","--methods"]
    assert set(worker["args"][5:]) <= set(plan["methods"])
    return dict(owner_pid=armed["pid"],owner_start_tick=stat[19],worker_pid=worker["pid"],
                worker_start_tick=cstat[19],worker_args=worker["args"],guarded_paths=list(map(str,locks)),
                armed_sha256=sha(drain/"armed.json"),source_sha256=sources)


def dispatch():
    out = L/"gdn-seed2-parallel-slot0"
    out.mkdir(exist_ok=True)
    with (out/"dispatch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        assignment = L/"assignment.json"
        plan = read(assignment)["models"]["gdn"]
        assert plan["protocol"] == sha(BASE/"endpoint_protocol.json") == GPROTO
        assert plan["pairs"]["slot0"] == [[q,2] for q in range(1,31,2)]
        assert plan["pairs"]["slot1"] == [[q,2] for q in range(2,31,2)]
        incoming = L/"incoming-gdn"
        folder = incoming/"slot0"
        rt = qualify("slot0",incoming,plan)
        digests = dict(assignment_sha256=sha(assignment), runtime_sha256=sha(folder/"graph/runtime.json"))
        cert = out/"slot0.json"
        rental = L/"gdn-4080-rng/rental"
        previous = rental/"slot0-kda-drained.json"
        check = read(rental/"checked_slot0.json")
        ref = L/"gdn-4080-rng/reference.json"
        assert check["reference_sha256"] == sha(ref) and all(read(ref)[k] == check[k] for k in ("noise","sampler","synthetic"))
        assert check["implementation_files"] == rt["sampler_execution"]["source_sha256"]
        for name,digest in check["implementation_files"].items():
            assert read(folder/"deployment.json")["files"][name] == digest
        old_kda = read(previous)
        assert (old_kda["current"],old_kda["seed"]) == (9,1) and len(old_kda["receipts"]) == 9
        if not cert.exists():
            if (L/"drain/gdn/complete.json").exists():
                print("Seed one closed. The normal collector issues the permit.",flush=True)
                return
            write(cert,dict(**digests, kind="parallel_second_seed_on_rental_gpu0", scope=plan["pairs"]["slot0"],
                            authorization="User requested immediate parallel seed 2 on 4080 SUPER 0",
                            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                            prior_kda_drain_sha256=sha(previous),sampler_verification_sha256=sha(rental/"checked_slot0.json"),
                            central_admission_sha256=sha(L/"gdn-admissions/slot0.json"),active_seed_one=running_seed_one(plan)))
        permit = read(cert)
        assert all(permit[k] == v for k,v in digests.items()) and permit["scope"] == plan["pairs"]["slot0"]
        target = REMOTE+"control/fleet-swap/gdn-permits/"
        args = ["rsync","-rt","--delay-updates","--timeout=180","-e",str(SSH)]
        subprocess.run([*args,"--ignore-existing",str(cert),target],check=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            received=Path(tmp)/"slot0.json"
            subprocess.run([*args,target+"slot0.json",str(received)],check=True)
            if sha(received) != sha(cert):
                standard = L/"gdn-permits/slot0.json"
                assert sha(received)==sha(standard) and read(standard)["previous_4090_drain_sha256"]==sha(L/"drain/gdn/complete.json")
        print("Rental permit verified",sha(cert),rt["backend_id"],flush=True)


if __name__ == "__main__":
    dispatch()
