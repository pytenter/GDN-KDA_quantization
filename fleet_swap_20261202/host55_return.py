"""Pull sealed host55 records, check their device lineage, and independently score them on Ling."""
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from prepare import B, LEG, read, sha, write
from placement import NEW, OPS
from host55 import DEVICES, ROOT55, owners
from gdn_return import atomic

sys.path.insert(0, str(B/"kda_canonical60"))
import collect as canonical
from canon_panel import cpu_score, formal, question, relative
sys.path.insert(0, str(B/"run/kda_rental_20261201"))
from graph_admission import certify

CONTROL = OPS/"host55"
INCOMING = CONTROL/"incoming"
DEST = "kda-aux.example.invalid"
PUBLIC = ("start.json","result.json","validated.json","score.json")


def pull():
    INCOMING.mkdir(exist_ok=True)
    relative_paths = [
        "ops/placement.json", "ops/checkpoint-verified.json", "ops/devices",
        "canonical60/run/kda/endpoints/formal",
    ]
    for slot in DEVICES:
        relative_paths.extend((f"ops/{slot}-sglang_sm86_native-routing.json", f"{slot}/deployment.json", f"{slot}/run/kda_fused/qualification",
                               f"{slot}/run/kda_cuda_graph/qualification"))
    routes = Path("/tmp/kda55-route-20261202-u1006")
    transport = (f"ssh -S {routes}/sock -o UserKnownHostsFile={routes}/known_hosts -o StrictHostKeyChecking=yes "
                 "-o UpdateHostKeys=no -o HostKeyAlgorithms=ssh-ed25519 -o BatchMode=yes -o ConnectTimeout=12")
    return subprocess.run(["rsync","-rtR","--delay-updates","--ignore-missing-args","--timeout=120",
                           "--exclude=*.log","--exclude=*.pt","--exclude=*.lock","--exclude=*.tmp",
                           "--exclude=.~tmp~","--files-from=-","-r","-e",transport, f"{DEST}:{ROOT55}/",str(INCOMING)+"/"],
                          input="\n".join(relative_paths)+"\n",text=True).returncode


def verify_device(slot, plan):
    root = INCOMING/slot
    device = INCOMING/"ops/devices"/slot
    admission = read(device/"admission.json")
    deployment = read(root/"deployment.json")
    assert deployment["uuid"] == admission["uuid"] == DEVICES[slot]
    eager, graph = (root/"run"/k/"qualification" for k in ("kda_fused","kda_cuda_graph"))
    before = read(eager/"qualified.json")
    for k in ("fixture","speed","token_replay"):
        assert sha(eager/(k+".json")) == before[k+"_sha256"]
    assert read(eager/"fixture.json")["pass_gate"] and before["gpu"] == DEVICES[slot]
    proof = certify(graph, dict(uuid=DEVICES[slot],backend_id=before["backend_id"]), plan["methods"], eager)
    scan = proof["runtime"]["sm86_prefill_gate_scan"]
    assert (scan["sm"],scan["BS"],scan["num_warps"],scan["num_stages"]) == (86,32,4,3)
    assert scan["source_sha256"] == "6d37f8f7bdfc5d430090f99106448f4051a9076c6df166fd2b96bafc61c601eb"
    assert scan["selector_sha256"] == sha(Path(__file__).with_name("host55_graph_start.py"))
    assert (admission["backend_id"],admission["runtime_sha256"],admission["qualification_sha256"],admission["smoke_sha256"]) == (
        proof["backend_id"],sha(graph/"runtime.json"),proof["admission"],proof["smoke"])
    old = read(LEG/"run/kda_fused/qualification/token_replay.json")
    fresh = read(eager/"token_replay.json")
    rt = fresh["runtime"]
    port=rt["moe_router"]
    assert (port["implementation"],port["compute_capability"],port["launch_with_pdl"])==("FlashInfer NoAuxTc","sm86",False)
    assert port["launcher_sha256"]==deployment["files"]["host55_router.py"]
    fixture=read(INCOMING/"ops"/(slot+"-sglang_sm86_native-routing.json"))
    assert fixture["uuid"]==DEVICES[slot] and fixture["implementation"]=="sglang_sm86_native"
    assert len(fixture["rows"])==6 and all(r["expert_sets_identical"] and r["max_abs_weight_error"]<2e-6 for r in fixture["rows"])
    for key in ("sglang","torch","model_index_sha256","model_config_sha256","git_config","common_server_args",
                "context_length","model_context_length","max_total_tokens","reserve_tokens","pool"):
        assert rt[key] == old["runtime"][key],key
    assert rt["actual_max_tokens"] >= 180224 and rt["gpu"] == DEVICES[slot]
    src, orig = rt["source_sha256"],old["runtime"]["source_sha256"]
    assert src.keys()==orig.keys()
    assert {k for k in src if src[k]!=orig[k]} == set(deployment["changed"])
    assert set(deployment["changed"]) == {"run.sh","kda_fused.sh","ling_bench.py","kda_fused_audit.py","kda_kernel_check.py"}
    checkpoint = read(INCOMING/"ops/checkpoint-verified.json")
    assert checkpoint["files"] == read(LEG/"run/kda/checkpoint_manifest.json")["checked_files"]
    assert fresh["rows"].keys() == old["rows"].keys()
    comparison = {}
    for key, row in fresh["rows"].items():
        control = old["rows"][key]
        assert row["identical"] and row["native"] == row["fused"]
        assert row["input_ids_sha256"] == control["input_ids_sha256"] and row["steps"]==control["steps"]
        samples = list(zip(row["fused"],control["fused"]))
        assert len(samples)==len(control["fused"])==len(row["fused"])==row["steps"]+1
        comparison[key] = dict(positions=len(samples), same_sample=sum(a["sampled"]==b["sampled"] for a,b in samples),
                               same_logits=sum(a["logits"]==b["logits"] for a,b in samples))
        assert comparison[key]["same_sample"] == comparison[key]["same_logits"] == len(samples)
    verified = CONTROL/"verified"/slot
    write(verified/"runtime.json",proof["runtime"])
    write(verified/"admission.json",dict(**admission, placement_sha256=sha(CONTROL/"placement.json"),
          cross_device_fixed_tokens=comparison, verified_runtime_sha256=sha(verified/"runtime.json")))
    return proof["runtime"]


def serve():
    plan = read(CONTROL/"placement.json")
    routing = owners(plan)
    assert plan["parent_assignment_sha256"] == sha(OPS/"assignment.json")
    protocol = read(NEW/"run/kda/endpoint_protocol.json")
    assert sha(NEW/"run/kda/endpoint_protocol.json") == plan["protocol"]
    runtimes = {}
    while True:
        rc = pull()
        # rsync 24 means an in-flight atomic progress file was replaced; retry the snapshot.
        if rc:
            atomic(CONTROL/"return-status.json",dict(utc=time.time(),transport_exit=rc))
            time.sleep(30)
            continue
        assert read(INCOMING/"ops/placement.json") == plan
        count = 0
        for slot,uuid in DEVICES.items():
            device = INCOMING/"ops/devices"/slot
            if not (device/"admission.json").is_file():
                continue
            if slot not in runtimes:
                runtimes[slot]=verify_device(slot,plan)
            rt=runtimes[slot]
            for n,seed in plan["pairs"][slot]:
                for method in plan["methods"]:
                    rel=relative(n,seed,method)
                    src,dst=formal(INCOMING/"canonical60")/rel,formal(NEW)/rel
                    if not (src/"score.json").is_file():
                        continue
                    if dst.exists():
                        assert read(dst/"host55_provenance.json")["independent_cpu_score_sha256"]==sha(src/"score.json")
                    else:
                        matches = [(p,read(p)) for p in (device/"loaded-model").glob(f"formal-q{n:02}-s{seed}-*.json")]
                        tag = f"formal-q{n:02}-s{seed}"
                        good = [(p,g) for p,g in matches if g.get("passed") and g.get("run")==tag and
                                (g["device"],g["backend_id"],g["guard_sha256"]) ==
                                (uuid,rt["backend_id"],rt["sm86_prefill_gate_scan"]["selector_sha256"])]
                        assert good and all(g["checks"] == {"warmup/DAMP16":17,**{"graph/"+m:17 for m in plan["methods"]}} for _,g in good)
                        canonical.verify(src,n,seed,method,plan["protocol"],protocol["cases"][question(n)],
                                         dict(uuid=uuid,backend_id=rt["backend_id"]),rt)
                        dst.parent.mkdir(parents=True,exist_ok=True)
                        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                            stage=Path(tmp)/"unit"
                            stage.mkdir()
                            for name in (*PUBLIC[:-1],"progress.json"):
                                if (src/name).exists():
                                    shutil.copy2(src/name,stage/name)
                            cpu_score(NEW,stage/"validated.json")
                            assert sha(stage/"score.json")==sha(src/"score.json")
                            write(stage/"host55_provenance.json",dict(slot=slot,uuid=uuid,placement_sha256=sha(CONTROL/"placement.json"),
                                  loaded_model_guard_sha256=[sha(p) for p,g in sorted(good)],
                                  independent_cpu_score_sha256=sha(stage/"score.json"),files={n:sha(src/n) for n in PUBLIC}))
                            stage.rename(dst)
                    count+=1
            if (device/"finished.json").is_file():
                finished=read(device/"finished.json")
                assert finished["gpu"]==uuid and finished["question_seeds"]==plan["pairs"][slot] and finished["methods"]==plan["methods"]
                write(CONTROL/"verified"/slot/"finished.json",finished)
        atomic(CONTROL/"return-status.json",dict(utc=time.time(),transport_exit=rc,admitted=sorted(runtimes),imported=count,
                                              assigned=len(routing)*len(plan["methods"])))
        if count==len(routing)*len(plan["methods"]) and all((CONTROL/"verified"/k/"finished.json").exists() for k in DEVICES):
            return
        time.sleep(40)


if __name__=="__main__":
    with (CONTROL/"return.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        serve()
