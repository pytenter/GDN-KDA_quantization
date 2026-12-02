"""Return closed rental requests to Ling, with their original GPU identity and an independent CPU score."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from graph_admission import certify
from shards import (CONTROL, COHORT, EXPERIMENT, PROTOCOL, PUBLIC_FILES, RENTAL, TRANSPORT, UUIDS,
                    atomic_new, formal, get_assignment, locked, protocol, read, sha, slot_name,
                    transfer, utc, write)


def validate(unit, key, method, seed, question, identity):
    result = read(unit/"result.json")
    start = read(unit/"start.json")
    cert = read(unit/"validated.json")
    score = read(unit/"score.json")
    runtime = result["runtime"]
    assert all(result[k] == start[k] for k in start if k != "start_utc")
    assert [result[k] for k in ("question","method","seed","model","scope","protocol_sha256")] == [
        key,method,seed,"kda","formal",PROTOCOL]
    assert (cert["sample"],cert["method"],cert["seed"],cert["protocol_sha256"]) == (key,method,seed,PROTOCOL)
    assert (runtime["backend_id"],runtime["gpu"]) == (identity["backend_id"],identity["uuid"])
    assert result["prompt_sha256_int64le"] == question["prompt_sha"]
    assert result["prompt_count"] == len(question["ids"]) and result["cap"] == question["cap"]
    assert runtime["max_total_tokens"] == runtime["context_length"] == runtime["model_context_length"] == 180224
    assert runtime["actual_max_tokens"] >= 180224 and runtime["reserve_tokens"] == 512
    ids = result["output_ids"]
    assert len(ids) == cert["token_count"] == result["writes_per_layer"] and result["next_reads_per_layer"] == len(ids)-1
    assert 0 < len(ids) <= question["cap"] and result["stop_ids"] == [156895]
    assert result["end"] == cert["finish"] == ("eos" if ids[-1]==156895 else "length")
    assert result["end"] == "eos" or len(ids) == question["cap"]
    assert sha(unit/"result.json") == cert["sha256"] == score["result_sha256"]
    assert (score["question_id"],score["method"],score["seed"]) == (key,method,seed)
    assert score["tokens"] == len(ids) and score["finish"] == result["end"]


def host_state(root, p=None):
    p = p or root/"formal_process.json"
    if not p.exists():
        return None
    process = read(p)
    base = Path("/proc")/str(process["pid"])
    try:
        fields = (base/"stat").read_text().rsplit(")",1)[1].split()
        if fields[19] != process["ticks"] or fields[0] == "Z":
            return None
        cmd = (base/"cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        values = (base/"environ").read_bytes().split(b"\0")
        cvd = next((v.split(b"=",1)[1].decode() for v in values if v.startswith(b"CUDA_VISIBLE_DEVICES=")),None)
        if not any((Path(a).name=="kda_fused_run.py" and b=="formal") or
                   (Path(a).name=="graph_run.py" and b in ("formal","qualify","smoke")) for a,b in zip(cmd,cmd[1:])):
            return None  # The wrapper can briefly still be in bash immediately after Popen.
        assert cvd == process["gpu"] and (base/"cwd").resolve() == root
        return dict(pid=process["pid"],ticks=fields[19],ppid=fields[1],argv=cmd,gpu=cvd)
    except (FileNotFoundError,ProcessLookupError):
        return None


def question_keys(plan, name):
    return [(f"aime26_{number:02}",seed,method) for number in plan["questions"][name]
            for seed in plan["seeds"] for method in plan["methods"]]


def get_backends(directory, eager_directory, methods, name, plan_sha):
    eager = read(eager_directory/"cross_machine.json")
    eager_id = eager["backend_id"]
    admitted = {eager_id: dict(backend_id=eager_id, uuid=eager["uuid"],
                admission=sha(eager_directory/"cross_machine.json"), runtime=read(eager_directory/"token_replay.json")["runtime"])}
    if (directory/"qualified.json").is_file() and (directory/"smoke.json").is_file():
        graph = certify(directory,eager,methods,eager_directory)
        admitted[graph["backend_id"]] = graph
    return admitted


def export_once(plan, assignment_sha):
    for slot in (0,1):
        name = slot_name(slot)
        root = RENTAL/name
        admission = TRANSPORT/"out/qualification"/name/"cross_machine.json"
        assert sha(admission) == plan["admission"][name]
        backends = get_backends(TRANSPORT/"out/graph_qualification"/name, admission.parent, plan["methods"], name, assignment_sha)
        questions = protocol(root)["cases"]
        expected = question_keys(plan,name)
        completed,active = [],[]
        for key,seed,method in expected:
            rel = Path(key)/str(seed)/method
            unit = formal(root)/rel
            dest = TRANSPORT/"out/units"/name/rel
            if (dest/"origin.json").is_file():
                completed.append(str(rel))
                continue
            if not unit.is_dir():
                continue
            if locked(unit/"worker.lock"):
                if (unit/"start.json").exists():
                    stamp = read(unit/"start.json")
                    identity = backends[stamp["runtime"]["backend_id"]]
                    assert stamp["runtime"] == identity["runtime"] and identity["uuid"] == UUIDS[slot]
                    progress = read(unit/"progress.json") if (unit/"progress.json").is_file() else {"tokens":0}
                    active.append(dict(unit=str(rel),start=stamp["start_utc"],**progress))
                continue
            if not (unit/"score.json").is_file():
                continue
            identity = backends[read(unit/"start.json")["runtime"]["backend_id"]]
            assert read(unit/"result.json")["runtime"] == identity["runtime"]
            validate(unit,key,method,seed,questions[key],identity)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=RENTAL/"ops") as tmp:
                stage = Path(tmp)/"unit"
                stage.mkdir()
                hashes = {}
                for file in PUBLIC_FILES:
                    src = unit/file
                    if file=="progress.json" and not src.is_file():
                        continue
                    os.link(src,stage/file)
                    hashes[file] = sha(stage/file)
                atomic_new(stage/"origin.json",dict(utc=utc(),slot=slot,uuid=UUIDS[slot],backend=identity["backend_id"],
                           assignment=assignment_sha,admission=identity["admission"],unit=str(rel),files=hashes))
                stage.rename(dest)
            completed.append(str(rel))
        assert len(active) <= 1
        state = root/"run/kda_cuda_graph/handover"
        transitioned = (state/"acquired.json").is_file()
        end = state/"formal_exit.json" if transitioned else root/"formal_exit.json"
        result = read(end) if end.is_file() else None
        worker = host_state(root,state/"worker.json") if transitioned else host_state(root)
        phase = read(state/"worker.json")["action"] if transitioned and (state/"worker.json").is_file() else "formal"
        write(TRANSPORT/"live"/(name+".json"),dict(utc=utc(),unix=time.time(),slot=slot,protocol_sha256=PROTOCOL,
              assignment=assignment_sha,device=UUIDS[slot],completed=completed,expected=len(expected),active=active,
              worker=worker,exit=result,phase=phase))


def import_once(plan, assignment_sha):
    target = CONTROL/"incoming"
    (target/"units").mkdir(parents=True,exist_ok=True)
    (target/"live").mkdir(exist_ok=True)
    transfer("kda-rental.example.invalid:live/",str(target/"live")+"/")
    transfer("kda-rental.example.invalid:out/units/",str(target/"units")+"/")
    graph_target = target/"graph_qualification"
    graph_target.mkdir(exist_ok=True)
    transfer("kda-rental.example.invalid:out/graph_qualification/",str(graph_target)+"/")
    count = 0
    for slot in (0,1):
        name = slot_name(slot)
        admission = CONTROL/"verified_rental"/name/"cross_machine.json"
        assert sha(admission) == plan["admission"][name]
        backends = get_backends(graph_target/name, admission.parent, plan["methods"], name, assignment_sha)
        for candidate in backends.values():
            if "smoke" in candidate:
                ack = CONTROL/("graph_"+name+".json")
                expected = dict(admission=candidate["admission"],smoke=candidate["smoke"],assignment=assignment_sha)
                atomic_new(ack,expected)
                sent = CONTROL/("graph_"+name+"_ack_sent.json")
                if not sent.exists():
                    transfer(ack,"kda-rental.example.invalid:control/")
                    atomic_new(sent, dict(sha256=sha(ack)))
        cases = protocol(COHORT)["cases"]
        for key,seed,method in question_keys(plan,name):
            rel = Path(key)/str(seed)/method
            dest = formal(COHORT)/rel
            source = target/"units"/name/rel
            if not (source/"origin.json").is_file():
                continue
            info = read(source/"origin.json")
            identity = backends[info["backend"]]
            assert info["assignment"] == assignment_sha and info["unit"] == str(rel)
            assert (info["slot"],info["uuid"],info["backend"],info["admission"]) == (
                        slot,UUIDS[slot],identity["backend_id"],identity["admission"])
            if dest.exists():
                # The original handover may briefly hold the empty next worker.lock.
                if not (dest/"rental_provenance.json").is_file():
                    if set(p.name for p in dest.iterdir()) <= {"worker.lock"}:
                        if locked(dest/"worker.lock"):
                            continue
                    else:
                        raise RuntimeError(f"refusing to replace existing Ling request {dest}")
                else:
                    assert read(dest/"rental_provenance.json")["origin_receipt"] == sha(source/"origin.json")
                    assert sha(dest/"result.json") == info["files"]["result.json"]
                    count += 1
                    continue
            assert set(info["files"]) in (set(PUBLIC_FILES),set(PUBLIC_FILES)-{"progress.json"})
            assert all(sha(source/file)==h for file,h in info["files"].items())
            validate(source,key,method,seed,cases[key],identity)
            assert read(source/"result.json")["runtime"] == identity["runtime"]
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=CONTROL) as tmp:
                stage = Path(tmp)/"unit"
                stage.mkdir()
                for file in info["files"]:
                    if file != "score.json":
                        shutil.copy2(source/file,stage/file)
                subprocess.run(["bash","run.sh","kda","score","--record",str(stage/"validated.json")],cwd=COHORT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
                assert read(stage/"score.json") == read(source/"score.json")
                assert sha(stage/"score.json") == info["files"]["score.json"]
                atomic_new(stage/"rental_provenance.json",dict(origin_receipt=sha(source/"origin.json"),
                     source=info,independent_cpu_score_sha256=sha(stage/"score.json")))
                if dest.exists():
                    # The fence only creates an empty lock before admission, never a started sample.
                    fence=dest/"worker.lock"
                    if fence.exists():
                        with fence.open("rb") as f:
                            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
                            assert list(dest.iterdir())==[fence]
                            fence.unlink()
                            dest.rmdir()
                    else:
                        dest.rmdir()
                stage.rename(dest)
            count += 1
            print(utc(),"verified and imported",name,rel,flush=True)
    return count


def service(mode):
    local = mode == "export"
    root = RENTAL/"ops" if local else CONTROL
    assignment = TRANSPORT/"control/assignment.json" if local else CONTROL/"assignment.json"
    with (root/(mode+".lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not assignment.is_file():
            time.sleep(3)
        plan,stamp = get_assignment(assignment),sha(assignment)
        if local:
            (TRANSPORT/"out/units").mkdir(exist_ok=True)
        while True:
            if local:
                export_once(plan,stamp)
                live = [read(TRANSPORT/"live"/(slot_name(i)+".json")) for i in (0,1)]
                if all(z["exit"] and z["exit"]["returncode"]==0 and len(z["completed"])==z["expected"] for z in live):
                    return
            else:
                try:
                    count = import_once(plan,stamp)
                except subprocess.CalledProcessError as e:
                    if e.cmd[0] != "rsync":
                        raise
                    write(root/"sync_status.json",dict(utc=utc(),transport="retry",code=e.returncode))
                    time.sleep(35)
                    continue
                write(root/"sync_status.json",dict(utc=utc(),transport="ok",verified=count))
                required = sum(len(question_keys(plan,slot_name(i))) for i in (0,1))
                if count==required and (CONTROL/"handoff/origin_finished.json").is_file():
                    live = [read(root/"incoming/live"/(slot_name(i)+".json")) for i in (0,1)]
                    if all(z["exit"] and z["exit"]["returncode"]==0 and len(z["completed"])==z["expected"] for z in live):
                        expected = {str(Path(q)/str(s)/m) for n in plan["questions"] for q,s,m in question_keys(plan,n)}
                        assert len(expected)==180 and expected=={str(f.parent.relative_to(formal(COHORT)))
                                                               for f in formal(COHORT).glob("*/*/*/score.json")}
                        with (EXPERIMENT/"run/kda.gpu.lock").open("a+") as gpu:
                            fcntl.flock(gpu,fcntl.LOCK_EX)
                            panel=COHORT/"run/kda/historical_panel_receipt.json"
                            if not panel.is_file() or not read(panel)["historical_panel_complete"]:
                                subprocess.run(["bash","close_panel.sh","kda"],cwd=COHORT,check=True)
                            assert read(panel)["historical_panel_complete"]
                        from hardware_summary import summarize
                        summarize()
                        atomic_new(root/"complete.json",dict(assignment=stamp,requests=180,rental_requests=count))
                        return
            time.sleep(18)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("export","import"))
    service(parser.parse_args().mode)
