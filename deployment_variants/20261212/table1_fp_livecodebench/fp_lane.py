"""Run exactly one Table 1 FP LiveCodeBench lane and preserve real worker exits."""

from contextlib import ExitStack
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


HOME=Path(__file__).resolve().parent
RUN=HOME.parents[1]
BASE=RUN.parents[1]
SOURCE=RUN/"source/b4610369d668c8932900bb644061bc6546e5fddccb038b08af7eb183cc2d2be1"
SHANGHAI=Path(os.environ["TABLE1_LOCK_ROOT"])


def device(model):
    key="TABLE1_"+model.upper()
    return os.environ[key+"_GPU_INDEX"],os.environ[key+"_GPU_UUID"]


OLD_FP_OWNER=(int(os.getenv("PRIOR_FP_PID","0")),int(os.getenv("PRIOR_FP_START_TICKS","0")))


def alive(pid,start):
    try:
        row=(Path("/proc")/str(pid)/"stat").read_text().rsplit(") ",1)[1].split()
        return row[0]!="Z" and int(row[19])==start
    except (FileNotFoundError,ProcessLookupError):
        return False


def set_lock(stack,path,nonblocking=False):
    handle=stack.enter_context(path.open("a"))
    fcntl.flock(handle,fcntl.LOCK_EX|(fcntl.LOCK_NB if nonblocking else 0))
    return handle


def main():
    os.umask(0o077)
    model=sys.argv[1]
    index,gpu=device(model)
    assert (RUN/"data"/f"{model}-lcb.json").is_file()
    sys.path.insert(0,str(SOURCE))
    import launch as original
    from protocol import digest, read, save, slot_cases, table_paths, utc
    sys.path.insert(0,str(RUN/"judge/source"))
    from collect import verify_result
    lane=RUN/"sites"/f"fp-only-gpu{index}"
    (lane/"attempts").mkdir(parents=True,exist_ok=True)
    status=lane/"status.json"
    def phase(value,**info):
        save(status,dict(phase=value,task="lcb",mode=1,model=model,gpu_uuid=gpu,time=utc(),**info))
    with ExitStack() as leases:
        lease=set_lock(leases,lane/"owner.lock",True)
        if model=="gdn" and OLD_FP_OWNER[0] and alive(*OLD_FP_OWNER):
            old_lane=RUN/"sites/1-gpu1"
            old=read(old_lane/"status.json")
            assert (old["task"],old["mode"],old["gpu_uuid"])==("lcb",1,gpu)
            # Hold the existing successor lane lease while the current FP worker drains.
            guard_path=RUN/"sites/0-offload-gpu1/owner.lock"
            with ExitStack() as guard:
                set_lock(guard,guard_path,True)
                phase("existing_fp_active",old_owner_pid=OLD_FP_OWNER[0],
                      current_attempt=old["attempt"],previous_int8_successor_fenced=True)
                while alive(*OLD_FP_OWNER):
                    time.sleep(5)
        if model=="kda":
            for name in ("fp-only-target-verified.json","fp-only-import.json"):
                assert (BASE/"ops"/name).is_file(),name
        devices=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,compute_cap",
                                          "--format=csv,noheader,nounits"],text=True,timeout=10)
        found=[tuple(x.strip() for x in line.split(",")) for line in devices.splitlines()]
        assert (index,gpu,"NVIDIA GeForce RTX 4090","8.9") in found,found
        table,release,frozen=table_paths(model,BASE)
        spec=spec_from_file_location("fp_frozen_table",frozen/"verify_frozen.py")
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        proof=module.verify(model,BASE,frozen/"TABLE1_CONFIG.lock.json")
        sys.path.insert(0,str(release))
        from backend import runtime_env
        from owner import compute
        env=runtime_env(model,BASE)
        cache=Path(os.environ.get("TABLE1_CACHE",str(Path.home()/".cache/table1-fp-only")))/model
        for name,subdir in (("XDG_CACHE_HOME",""),("TRITON_CACHE_DIR","triton"),
                            ("CUDA_CACHE_PATH","cuda"),("FLASHINFER_WORKSPACE_BASE","flashinfer")):
            path=cache/subdir
            path.mkdir(parents=True,exist_ok=True)
            env[name]=str(path)
        receipts=BASE/"ops/fp-only-import.json"
        held=[] if model=="gdn" else read(receipts)["held_missing_receipt"]
        assert len(held)<=1
        data=RUN/"data"/f"{model}-lcb.json"
        prepared=digest(data)
        cases=read(data)["cases"]
        assert len(cases)==len({c["id"] for c in cases})==182
        if model=="kda":
            assert read(receipts)["prepared_sha256"]==prepared
        logical_sites=("1","0") if model=="gdn" else ("a","b","c")
        physical=set_lock(leases,SHANGHAI/f"physical-gpu{index}.lock")
        offload=set_lock(leases,SHANGHAI/"lcb-rebalance-20261210"/f"physical-gpu{index}.lock")
        assert not compute(gpu),compute(gpu)
        save(lane/"provenance.json",dict(model=model,gpu_uuid=gpu,pid=os.getpid(),
              prepared_sha256=prepared,modes=[1],task="lcb",seed=1,protocol_lock=proof,
              old_fp_owner=OLD_FP_OWNER if model=="gdn" else None))
        base_env=original.worker_env
        original.SOURCE=HOME

        def checked(logical,target):
            count=0
            for case in target:
                path=RUN/"cases"/model/"lcb/1"/case["id"]/"1/result.json"
                if path.is_file():
                    _,result=verify_result(RUN,model,"lcb",1,case,prepared)
                    assert result["site"]==logical
                    score=path.with_name("score.json")
                    if score.is_file():
                        assert read(score)["result_sha256"]==digest(path)
                    count+=1
            return count

        errors=[]
        for logical in logical_sites:
            target=[case for case in slot_cases(model,logical,cases) if case["id"] not in held]
            completed=checked(logical,target)
            if completed==len(target):
                continue
            def scoped_env(args,settings,attempt,device,task,mode,gate):
                assert (task,mode,gate,device)==("lcb",1,False,gpu)
                assignment=attempt/"fp-scope.json"
                save(assignment,dict(model=model,configuration=1,logical_site=logical,gpu_uuid=gpu,
                     prepared_sha256=prepared,cases=[case["id"] for case in target]),exclusive=True)
                selected=base_env(args,settings,attempt,device,task,mode,gate)
                selected.update(TABLE1_FP_SCOPE=str(assignment),TABLE1_FP_SOURCE=str(SOURCE))
                if model=="gdn":
                    selected["GDN_MODEL_PATH"]=os.environ["GDN_MODEL_PATH"]
                return selected
            original.worker_env=scoped_env
            args=SimpleNamespace(model=model,base=BASE,run=RUN,site=logical)
            result=original.owned_attempt(args,env,lane,gpu,"lcb",1,False,
                (lease.fileno(),physical.fileno(),offload.fileno()),compute)
            if result is None:
                errors.append(logical)
                break
            assert checked(logical,target)==len(target)
        phase("incomplete" if errors else ("awaiting_missing_receipt" if held else "generation_closed"),
              failure_sites=errors,held_case_ids=held)
        return int(bool(errors))


if __name__=="__main__":
    raise SystemExit(main())
