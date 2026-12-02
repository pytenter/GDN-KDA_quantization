"""Verify the two Ada deployments, allocate whole questions, and observe request ownership."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from deployment import COHORT, EXPERIMENT, ORIGINAL_UUID, PROTOCOL, RENTAL, UUIDS, read, sha, write

CONTROL = EXPERIMENT / "run/kda_rental_20261201"
TRANSPORT = RENTAL / "transport"
PYTHON = "/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python"
ORIGIN_BACKEND = "ling-kda-v-recurrent-writeback-7397a6b3bbdca9fd53174cbf3451f11f502a464c51c40006e1946fd2ca0b4537"
PUBLIC_FILES = ("start.json", "progress.json", "result.json", "validated.json", "score.json")
QUAL_FILES = ("fixture.json", "token_replay.json", "speed.json", "qualified.json", "free_smoke.json")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_new(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Immutable receipt differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        tmp = Path(file.name)
        json.dump(data, file, sort_keys=True, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def locked(path):
    try:
        with path.open("rb") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def protocol(root):
    file = root / "run/kda/endpoint_protocol.json"
    assert sha(file) == PROTOCOL
    return read(file)


def formal(root):
    return root / "run/kda/endpoints/formal"


def slot_name(slot):
    assert slot in (0, 1)
    return f"slot{slot}"


def qroot(name):
    return RENTAL / name / "run/kda_fused/qualification"


def check_qualification(directory, reference, build, slot):
    cert = read(directory / "qualified.json")
    assert cert["protocol_sha256"] == PROTOCOL and cert["gpu"] == UUIDS[slot]
    for file in ("fixture", "speed", "token_replay"):
        assert cert[file + "_sha256"] == sha(directory / (file + ".json"))
    assert read(directory / "fixture.json")["pass_gate"]
    actual, old = (read(p / "token_replay.json") for p in (directory, reference))
    runtime = actual["runtime"]
    assert runtime["backend_id"] == cert["backend_id"] and runtime["gpu"] == UUIDS[slot]
    for key in ("sglang","torch","model_config_sha256","git_config","model_index_sha256","pool",
                "context_length","max_total_tokens","model_context_length","reserve_tokens","common_server_args"):
        assert runtime[key] == old["runtime"][key], key
    assert runtime["common_server_args"] == build["server_args"] and runtime["actual_max_tokens"] >= 180224
    orig_src, new_src = old["runtime"]["source_sha256"], runtime["source_sha256"]
    assert set(orig_src) == set(new_src)
    routing = {"kda_fused.sh","run.sh","ling_bench.py","kda_kernel_check.py","kda_fused_audit.py"}
    assert {k for k in orig_src if orig_src[k] != new_src[k]} == routing
    assert set(old["rows"]) == set(actual["rows"]) and len(actual["rows"]) == 12
    count = 0
    across = {}
    for name, row in actual["rows"].items():
        before = old["rows"][name]
        assert row["identical"] and row["native"] == row["fused"], name
        assert row["input_ids_sha256"] == before["input_ids_sha256"] and row["steps"] == before["steps"], name
        assert len(row["fused"]) == len(before["fused"]) == row["steps"] + 1
        pairs = list(zip(row["fused"],before["fused"]))
        across[name] = dict(positions=len(pairs), exact_logits=sum(x["logits"]==y["logits"] for x,y in pairs),
            same_top1=sum(x["top1"]==y["top1"] for x,y in pairs),
            same_sample=sum(x["sampled"]==y["sampled"] for x,y in pairs),
            first_differing_step=next((x["step"] for x,y in pairs if x!=y),None),
            initial_state_equal=pairs[0][0]["saved_by_layer"]==pairs[0][1]["saved_by_layer"])
        count += len(row["fused"])
    smoke = read(directory / "free_smoke.json")
    original = read(reference / "free_smoke.json")
    assert smoke["backend_id"] == cert["backend_id"] and len(smoke["methods"]) == 9
    assert smoke["methods"].keys() == original["methods"].keys()
    smoke_4090 = {}
    for name, row in smoke["methods"].items():
        old_smoke = original["methods"][name]
        smoke_4090[name] = row["token_sha256"] == old_smoke["token_sha256"]
        assert row["end"] == old_smoke["end"] and row["tokens"] == old_smoke["tokens"] == 12
    return dict(slot=slot, uuid=UUIDS[slot], backend_id=cert["backend_id"], protocol_sha256=PROTOCOL,
                methods=9, replay_trajectories=len(actual["rows"]), compared_readouts=count,
                fixed_token_4090_comparison=across,free_smoke_4090_equal=smoke_4090,
                qualification={file:sha(directory / file) for file in QUAL_FILES},
                reference={file:sha(reference / file) for file in QUAL_FILES})


def publish_qualification(slot):
    name = slot_name(slot)
    root = RENTAL / name
    build = read(root / "build.json")
    evidence = check_qualification(qroot(name), RENTAL / "reference_4090", build, slot)
    assert read(RENTAL / "ops/verified_runtime_and_model.json")["model_files"] == 42
    meta = root / "deployment.json"
    assert all(sha(root / n) == h for n, h in read(meta)["source_sha256"].items())
    evidence["deployment_sha256"] = sha(meta)
    dest = TRANSPORT / "out/qualification" / name
    if dest.exists():
        assert read(dest / "cross_machine.json") == evidence
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for file in QUAL_FILES:
            shutil.copy2(qroot(name) / file, stage / file)
        shutil.copy2(meta, stage / meta.name)
        for method,row in read(qroot(name)/"free_smoke.json")["methods"].items():
            for directory,tree,field in (("native","kda","original"),("fused","kda_fused","fused")):
                unit=root/"run"/tree/"endpoints/smoke/aime26_11/1"/method
                result=read(unit/"result.json")
                assert sha(unit/"result.json")==row[field]==read(unit/"validated.json")["sha256"]
                assert result["runtime"]["gpu"]==UUIDS[slot] and result["token_sha256_int64le"]==row["token_sha256"]
                target=stage/"local_smokes"/method/directory
                target.mkdir(parents=True)
                for file in ("result.json","validated.json"):
                    shutil.copy2(unit/file,target/file)
        atomic_new(stage / "cross_machine.json", evidence)
        stage.rename(dest)


def get_assignment(file):
    doc = read(file)
    assert doc["protocol_sha256"] == PROTOCOL and doc["seeds"] == [1]
    qids = [q for group in doc["questions"].values() for q in group]
    assert sorted(qids) == list(range(11,31)) and len(doc["methods"]) == 9
    assert set(doc["questions"]) == {"origin","slot0","slot1"}
    return doc


def rental_formal(slot):
    name = slot_name(slot)
    root = RENTAL / name
    publish_qualification(slot)
    assignment = get_assignment(TRANSPORT / "control/assignment.json")
    evidence = TRANSPORT / "out/qualification" / name / "cross_machine.json"
    assert sha(evidence) == assignment["admission"][name]
    questions = assignment["questions"][name]
    assert questions and read(root / "deployment.json")["uuid"] == UUIDS[slot]
    with (root / "slot.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, TRITON_CACHE_DIR=str(RENTAL/f"cache/{name}/triton"),
                   CUDA_CACHE_PATH=str(RENTAL/f"cache/{name}/cuda"), XDG_CACHE_HOME=str(RENTAL/f"cache/{name}"),
                   HF_HOME=str(RENTAL/f"cache/{name}/hf"))
        command = ["bash","kda_fused.sh","formal","--questions",*map(str,questions),"--seeds","1"]
        with subprocess.Popen(command, cwd=root, env=env) as worker:
            ticks = (Path("/proc")/str(worker.pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
            write(root / "formal_process.json",dict(utc=utc(),pid=worker.pid,ticks=ticks,argv=command,
                  gpu=UUIDS[slot],assignment=sha(TRANSPORT / "control/assignment.json")))
            code = worker.wait()
        write(root / "formal_exit.json",dict(utc=utc(),pid=worker.pid,ticks=ticks,returncode=code))
        if code:
            raise SystemExit(code)


def transfer(source, destination):
    subprocess.run(["rsync","-rt","--delay-updates","--timeout=180","-e",
                    str(CONTROL/"transport_keys/ssh-transfer"),str(source),str(destination)],check=True)


def send_assignment(file):
    while True:
        try:
            transfer(file,"kda-rental.example.invalid:control/")
            return
        except subprocess.CalledProcessError as error:
            write(CONTROL/"assignment_transfer_retry.json",dict(utc=utc(),exit=error.returncode))
            time.sleep(30)


def await_admission():
    target = CONTROL / "verified_rental"
    target.mkdir(exist_ok=True)
    transfer("kda-rental.example.invalid:out/qualification/",str(target)+"/")
    build = read(COHORT / "build.json")
    reference = COHORT / "run/kda_fused/qualification"
    admitted = {}
    for i in range(2):
        name = slot_name(i)
        evidence = check_qualification(target/name,reference,build,i)
        deployed = target/name/"deployment.json"
        deployment = read(deployed)
        assert deployment["parent_source_sha256"] == build["source_sha256"]
        assert deployment["uuid"] == UUIDS[i] and deployment["protocol_sha256"] == PROTOCOL
        assert deployment["parent_qualified_sha256"] == sha(reference/"qualified.json")
        source = read(target/name/"token_replay.json")["runtime"]["source_sha256"]
        assert all(source[n] == h for n,h in deployment["source_sha256"].items() if n in source)
        assert all(deployment["source_sha256"][n]==h for n,h in build["source_sha256"].items()
                   if n not in deployment["resource_changes"])
        evidence["deployment_sha256"] = sha(deployed)
        receipt = target/name/"cross_machine.json"
        assert read(receipt) == evidence
        for method,row in read(target/name/"free_smoke.json")["methods"].items():
            tokens=[]
            for label,field in (("native","original"),("fused","fused")):
                unit=target/name/"local_smokes"/method/label
                assert sha(unit/"result.json")==row[field]==read(unit/"validated.json")["sha256"]
                result=read(unit/"result.json")
                assert result["runtime"]["gpu"]==UUIDS[i] and result["protocol_sha256"]==PROTOCOL
                tokens.append(result["output_ids"])
            assert tokens[0]==tokens[1] and len(tokens[0])==12
        admitted[name] = sha(receipt)
    ours, peer = [read(target/slot_name(i)/"token_replay.json")["rows"] for i in range(2)]
    assert ours==peer, "the two rental GPUs disagree on held-out identical drives"
    for method in protocol(COHORT)["formal_methods"]:
        smokes = [read(target/slot_name(i)/"free_smoke.json")["methods"][method]["token_sha256"] for i in range(2)]
        assert smokes[0]==smokes[1],method
    return admitted


def switch_origin():
    sys.path.insert(0,str(EXPERIMENT))
    import kda_handover
    base = COHORT/"run/kda"
    kda_handover.BASE = base
    p = protocol(COHORT)
    units = [formal(COHORT)/q/"1"/method for q in p["cases"] for method in p["formal_methods"]]
    status = CONTROL/"handoff"
    status.mkdir(exist_ok=True)
    with (EXPERIMENT/"run/kda.gpu.lock").open("a+") as gpu:
        kda_handover.drain(gpu,units,expected_backend=ORIGIN_BACKEND,status_dir=status)
        atomic_new(status/"acquired.json",dict(old_gpu="GPU-"+ORIGINAL_UUID,protocol_sha256=PROTOCOL))
        while not (CONTROL/"assignment.json").is_file():
            time.sleep(2)
        assignment = get_assignment(CONTROL/"assignment.json")
        questions = [q for q in assignment["questions"]["origin"] if any(
                     not (formal(COHORT)/f"aime26_{q:02}"/"1"/m/"score.json").is_file() for m in p["formal_methods"])]
        if questions:
            subprocess.run(["bash","kda_fused.sh","formal","--questions",*map(str,questions),"--seeds","1"],
                           cwd=COHORT,check=True)
        atomic_new(status/"origin_finished.json",dict(assignment_sha256=sha(CONTROL/"assignment.json"),
                   questions=assignment["questions"]["origin"]))


def coordinate():
    p = protocol(COHORT)
    with (CONTROL/"coordinator.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        admitted = await_admission()
        dest = CONTROL/"assignment.json"
        if dest.is_file():
            assert get_assignment(dest)["admission"] == admitted
            send_assignment(dest)
            return
        status = CONTROL/"handoff"
        status.mkdir(exist_ok=True)
        proc = subprocess.Popen([sys.executable,"-Bu",__file__,"switch-origin"])
        while not any((status/n).exists() for n in ("draining.json","acquired.json")):
            if proc.poll() is not None:
                raise RuntimeError(f"origin handover exited {proc.returncode}")
            time.sleep(1)
        # The old worker owns only its current request, and its next one is fenced.
        # Keep whole questions on one device, including every question already started.
        groups = {"origin":[],"slot0":[],"slot1":[]}
        loads = {k:0 for k in groups}
        untouched = []
        for key in p["cases"]:
            q = int(key.rsplit("_",1)[1])
            units = [formal(COHORT)/key/"1"/m for m in p["formal_methods"]]
            if any((u/"start.json").is_file() or (u/"validated.json").is_file() for u in units):
                groups["origin"].append(q)
                loads["origin"] += sum(not (u/"score.json").is_file() for u in units)
            else:
                untouched.append(q)
        for q in untouched:
            label = min(loads,key=loads.get)
            groups[label].append(q)
            loads[label] += len(p["formal_methods"])
        assert all(groups.values())
        for label in ("slot0","slot1"):
            for q in groups[label]:
                unit = formal(COHORT)/f"aime26_{q:02}"
                assert not any(unit.glob("*/*/start.json")) and not any(unit.glob("*/*/validated.json"))
        data = dict(utc=utc(),protocol_sha256=PROTOCOL,seeds=[1],methods=p["formal_methods"],questions=groups,
                    admission=admitted,remaining_at_allocation=loads,
                    policy="Keep every started question on Ling; assign whole untouched questions to the smallest remaining request count.",
                    blocking="All nine methods for each question run on a single physical GPU. Report accelerator-stratified results and the matched task-level total.")
        atomic_new(dest,data)
        get_assignment(dest)
        send_assignment(dest)
        print("assignment committed", groups, loads, flush=True)
        if proc.wait():
            raise RuntimeError("original shard exited unsuccessfully")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "admit":
        publish_qualification(int(sys.argv[2]))
    elif action == "rent":
        rental_formal(int(sys.argv[2]))
    elif action == "coordinate":
        coordinate()
    elif action == "switch-origin":
        switch_origin()
    else:
        raise ValueError(action)
