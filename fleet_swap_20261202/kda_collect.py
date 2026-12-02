"""Continue the exact 540-key KDA index across the mid-run device placement change."""
import ctypes
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
from prepare import B,K0,LEG,read,sha,write
from placement import OPS,EXT,NEW
from host55 import DEVICES, owners
from gdn_return import atomic

sys.path.insert(0,str(B/"kda_canonical60"))
import collect as original
from canon_panel import pairs, question, formal, relative, is_legacy

PUBLIC=("start.json","result.json","validated.json","score.json")


def retire_old():
    # Only the original CPU indexer is superseded. Its sole job after the last
    # rental import would be polling slots whose remaining assignments moved here.
    p=Path("/proc/2500166")
    command=str(B/"kda_canonical60/collect.py").encode()
    def matches():
        try:
            return command in (p/"cmdline").read_bytes().split(b"\x00") and (p/"stat").read_text().rsplit(")",1)[1].split()[0]!="Z"
        except (FileNotFoundError,ProcessLookupError):
            return False
    lockpath=EXT/"ops/collector.lock"
    lockfile=lockpath.open("a+")
    try:
        while True:
            try:
                fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return lockfile
            except BlockingIOError:
                if not matches():
                    raise RuntimeError("An unexpected CPU collector owns the old index")
                if (p/"task/2500166/children").read_text().strip():
                    time.sleep(1)
                    continue
                libc=ctypes.CDLL(None,use_errno=True)
                descriptor=libc.syscall(434,2500166,0)
                if descriptor<0:
                    time.sleep(1)
                    continue
                try:
                    if matches() and not (p/"task/2500166/children").read_text().strip():
                        ret=libc.syscall(424,descriptor,int(signal.SIGTERM),ctypes.c_void_p(),0)
                        if ret<0 and ctypes.get_errno()!=3:raise OSError(ctypes.get_errno(),"pidfd_send_signal")
                finally:
                    os.close(descriptor)
                time.sleep(1)
    except BaseException:
        lockfile.close()
        raise


def run():
    frozen,protocol=original.panel("origin")
    existing=original.sources(frozen)
    assignment=read(OPS/"assignment.json")
    plan=assignment["models"]["kda"]
    transfer={(q,seed):slot for slot,ps in plan["pairs"].items() for q,seed in ps}
    extra_path=OPS/"host55/placement.json"
    extra=read(extra_path) if extra_path.exists() else None
    if extra:
        assert extra["parent_assignment_sha256"]==sha(OPS/"assignment.json") and extra["protocol"]==plan["protocol"]
        added=owners(extra)
        assert added.keys()<=transfer.keys()
        transfer.update(added)
    qualified={}
    cached={}
    old_lock=None
    while True:
        if old_lock is None and (OPS/"storage/ack/verified.json").is_file():
            old_lock=retire_old()
            write(EXT/"fleet-placement.json",dict(assignment=str(OPS/"assignment.json"),
                  sha256=sha(OPS/"assignment.json"),collector=str(Path(__file__).resolve()),new_records=str(NEW)))
        for slot,root in (("ling0",K0),("ling1",LEG)):
            path=OPS/"devices"/slot/"admission.json"
            if slot in qualified or not path.is_file():continue
            proof=read(path)
            qual=root/"run/kda_cuda_graph/qualification"
            rt=read(qual/"runtime.json")
            assert proof["uuid"]==rt["gpu"]==plan["devices"][slot]
            assert proof["backend_id"]==rt["backend_id"]
            assert proof["smoke_sha256"]==sha(qual/"smoke.json")
            assert proof["qualification_sha256"]==sha(qual/"qualified.json") and proof["runtime_sha256"]==sha(qual/"runtime.json")
            qualified[slot]=(proof,rt)
        if extra:
            for slot,uuid in DEVICES.items():
                folder=OPS/"host55/verified"/slot
                if slot in qualified or not (folder/"admission.json").is_file():continue
                proof,rt=read(folder/"admission.json"),read(folder/"runtime.json")
                assert proof["runtime_sha256"]==proof["verified_runtime_sha256"]==sha(folder/"runtime.json")
                assert proof["placement_sha256"]==sha(extra_path)
                assert uuid==rt["gpu"]==proof["uuid"] and rt["backend_id"]==proof["backend_id"]
                qualified[slot]=(proof,rt)
        rows=[]
        by={m:{str(s):dict(correct=0,scored=0) for s in (1,2)} for m in plan["methods"]}
        old_count=0
        for slot,qs in frozen["questions"].items():
            for n in qs:
                for seed in (1,2):
                    old=is_legacy(n,seed)
                    new=transfer.get((n,seed))
                    destroot=LEG if old else EXT
                    for m in plan["methods"]:
                        rel=relative(n,seed,m)
                        location=formal(NEW if new else destroot)/rel
                        if not (location/"score.json").exists():continue
                        if new:
                            proof,rt=qualified[new]
                            dev={"uuid":proof["uuid"],"backend_id":proof["backend_id"]}
                        else:
                            dev=frozen["devices"][slot]
                            rt=None if old else existing[slot]
                        sig=tuple((s.st_ino,s.st_size,s.st_mtime_ns) for s in ((location/k).stat() for k in PUBLIC))
                        if location not in cached or sig!=cached[location][0]:
                            row=original.verify(location,n,seed,m,frozen["original_protocol_sha256"] if old else plan["protocol"],
                                                protocol["cases"][question(n)],dev,rt)
                            if not old and not new and slot!="origin":
                                assert read(location/"rental_provenance.json")["independent_cpu_score_sha256"]==row["score_sha256"]
                            if new in DEVICES:
                                assert read(location/"host55_provenance.json")["independent_cpu_score_sha256"]==row["score_sha256"]
                            cached[location]=(sig,row)
                        row=cached[location][1]
                        if new and old_lock is not None:
                            dst=formal(EXT)/rel
                            dst.parent.mkdir(parents=True,exist_ok=True)
                            if not os.path.lexists(dst):
                                dst.symlink_to(location, target_is_directory=True)
                            assert dst.is_symlink() and dst.resolve()==location
                        rows.append(row)
                        old_count+=int(old)
                        bucket=by[m][str(seed)]
                        bucket["correct"]+=int(row["correct"])
                        bucket["scored"]+=1
        status=dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),total=540,scored=len(rows),legacy_scored=old_count,
                    extension_scored=len(rows)-old_count,original_total=180,additional_total=360,pending_or_in_progress=540-len(rows),
                    by_method_and_seed=by,transport="verified rental return, additional blocks on Ling and host55" if extra else "verified rental return, additional blocks on Ling",
                    protocol_sha256=plan["protocol"],original_protocol_sha256=plan["legacy_protocol"],placement_sha256=sha(OPS/"assignment.json"))
        if extra:status["host55_placement_sha256"]=sha(extra_path)
        atomic(OPS/"kda-status.json",status)
        if old_lock is not None:atomic(EXT/"status.json",status)
        original_manager_done=EXT/"ops/finished.json"
        added_done=not extra or all((OPS/"host55/verified"/s/"finished.json").is_file() for s in DEVICES)
        if len(rows)==540 and old_lock is not None and original_manager_done.is_file() and added_done and all((OPS/"devices"/s/"finished.json").is_file() for s in ("ling0","ling1")):
            assert old_count==180 and len({(r["question"],r["seed"],r["method"]) for r in rows})==540
            assert read(original_manager_done)["requests"]==len(pairs(frozen,"origin"))*len(plan["methods"])
            methods={}
            for m in plan["methods"]:
                byq={question(q):{str(r["seed"]):r["correct"] for r in rows if r["method"]==m and r["question"]==question(q)} for q in range(1,31)}
                assert all(set(z)=={"1","2"} for z in byq.values())
                hits=sum(sum(r.values()) for r in byq.values())
                methods[m]=dict(correct=hits,scored=60,accuracy=hits/60,per_question=byq)
            out=EXT/"sample_index.json"
            write(out,sorted(rows,key=lambda r:(r["question"],r["seed"],r["method"])))
            write(EXT/"complete.json",dict(methods=methods,total=540,requests_sha256=sha(out),
                  assignment_sha256=sha(EXT/"assignment.json"),placement_sha256=sha(OPS/"assignment.json"),
                  **({"host55_placement_sha256":sha(extra_path)} if extra else {})))
            return
        time.sleep(25)


if __name__=="__main__":
    with (OPS/"kda-combined-collector.lock").open("a+") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

