"""Prepare and run the separate Ling 176K cohort on the study's KDA GPU."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from endpoint_protocol import FORMAL, LING_RUN
from kda_handover import can_lock, drain, utc
from study import EXP, ROOT, digest, read, save_json

PARENT = ROOT / "run/kda"
PARENT_FUSED = ROOT / "run/kda_fused"
COHORT = ROOT / "cohorts/kda_176k"
PATCH = ROOT / "kda_176k.patch"
CONTEXT = 176 * 1024
SOURCES = (
    "study.py", "endpoint_protocol.py", "generate.py", "ling_bench.py", "models.py", "plans.py",
    "mixed.py", "kda_fast_state.py", "kda_fused_run.py", "kda_kernel_check.py", "kda_fused_audit.py",
    "kda_fused.sh", "run.sh", "score.py", "paired_readouts.py", "qualify.py", "summarize.py",
    "report_zh.py", "seal.py", "close_panel.sh",
)


def link_input(link, source):
    if not source.exists():
        raise FileNotFoundError(source)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(source, link.parent), target_is_directory=source.is_dir())


def check_manifest(root):
    manifest = root / "run/kda/endpoint_protocol.json"
    old = read(PARENT / "endpoint_protocol.json")
    new = read(manifest)
    expected = copy.deepcopy(old)
    expected.update(cohort="kda_176k", context_length=CONTEXT, reserve_tokens=512,
                    parent_protocol_sha256=digest(PARENT / "endpoint_protocol.json"))
    budgets = {}
    for key, case in expected["cases"].items():
        prompt = len(case["ids"])
        assert case["cap"] == 262144 - prompt - 512
        case["cap"] = CONTEXT - prompt - 512
        budgets[key] = case["cap"]
    assert new == expected
    assert list(budgets) == [f"aime26_{n:02}" for n in range(11, 31)]
    assert new["formal_methods"] == FORMAL["kda"] and len(set(FORMAL["kda"])) == 9
    assert new["historical_seeds"] == [1]
    return budgets


def prepare():
    if COHORT.exists():
        saved = read(COHORT / "build.json")
        assert digest(PATCH) == saved["patch_sha256"]
        for name, sha in saved["source_sha256"].items():
            assert digest(COHORT / name) == sha, name
        assert saved["protocol_sha256"] == digest(COHORT / "run/kda/endpoint_protocol.json")
        check_manifest(COHORT)
        return
    active = read(PARENT_FUSED / "handover/active_backend.json")
    qual = PARENT_FUSED / "qualification"
    assert active["qualified_sha256"] == digest(qual / "qualified.json")
    assert read(qual / "qualified.json")["speed_sha256"] == digest(qual / "speed.json")
    runtime = read(qual / "speed.json")["runtime"]
    assert runtime["backend_id"] == active["backend_id"]
    for name, sha in runtime["source_sha256"].items():
        if name.endswith((".py", ".sh")) and "/" not in name:
            assert digest(ROOT / name) == sha, name

    old_flags = read(LING_RUN / "control/REAL_MODEL_EXECUTION_CONTRACT.json")["common_server_args"]
    flags = list(old_flags)
    for flag in ("--context-length", "--max-total-tokens"):
        at = flags.index(flag) + 1
        assert flags.count(flag) == 1 and flags[at] == "262144"
        flags[at] = str(CONTEXT)
    historical = (EXP / "ling-four-codec-aime26-176k-formal-01" /
                  "LING_KDA_GROUP32_FOUR_CODEC_AIME26_176K_SEED1_V1/control/REAL_MODEL_EXECUTION_CONTRACT.json")
    if historical.exists():
        assert read(historical)["common_server_args"] == flags

    with tempfile.TemporaryDirectory(dir=COHORT.parent) as scratch:
        build = Path(scratch)
        for name in SOURCES:
            shutil.copy2(ROOT / name, build / name)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-s", "-p1", "-i", str(PATCH)], cwd=build, check=True)
        (build / "README.md").symlink_to("../../README.md")
        base = build / "run/kda"
        for name in ("reference", "fit", "replay", "fixed", "checkpoint_manifest.json",
                     "codec_cpu.json", "codec_cuda.json", "qualification/real_model.json"):
            link_input(base / name, PARENT / name)
        link_input(build / "parent_256k_protocol.json", PARENT / "endpoint_protocol.json")
        link_input(build / "timing_reference_256k", PARENT / "endpoints/formal/aime26_11/1/H8")
        subprocess.run([sys.executable, "-B", "endpoint_protocol.py", "kda"], cwd=build, check=True)
        budgets = check_manifest(build)
        fresh = base / "endpoints/formal"
        assert not fresh.exists()
        save_json(build / "build.json", dict(
            created_utc=utc(), context_length=CONTEXT, reserve_tokens=512, max_new_tokens=budgets,
            target_units=len(budgets)*len(FORMAL["kda"]), formal_mode="fresh native generation per question, method and seed",
            server_args=flags, historical_server_contract_sha256=digest(historical) if historical.exists() else None,
            parent_protocol_sha256=digest(PARENT / "endpoint_protocol.json"),
            parent_fused_backend=active["backend_id"], parent_qualified_sha256=active["qualified_sha256"],
            protocol_sha256=digest(base / "endpoint_protocol.json"), patch_sha256=digest(PATCH),
            parent_source_sha256={s:digest(ROOT / s) for s in SOURCES},
            source_sha256={s:digest(build / s) for s in SOURCES},
        ))
        os.rename(build, COHORT)


def compare_smoke():
    new = COHORT / "run/kda_fused"
    build = read(COHORT / "build.json")
    previous_stamp = build["parent_protocol_sha256"]
    methods = {}
    for label in FORMAL["kda"]:
        relative = Path("endpoints/smoke/aime26_11/1") / label
        refs = []
        for root, stamp in ((PARENT_FUSED, previous_stamp), (new, build["protocol_sha256"])):
            unit = root / relative
            cert = read(unit / "validated.json")
            assert cert["protocol_sha256"] == stamp and cert["sha256"] == digest(unit / "result.json")
            refs.append(read(unit / "result.json"))
        before, after = refs
        for key in ("output_ids", "stop_ids", "end", "cap", "seed", "prompt_sha256_int64le",
                    "writes_per_layer", "next_reads_per_layer"):
            assert before[key] == after[key], (label, key)
        runtime = after["runtime"]
        assert runtime["common_server_args"] == build["server_args"]
        assert runtime["model_context_length"] == runtime["context_length"] == runtime["max_total_tokens"] == CONTEXT
        assert runtime["actual_max_tokens"] >= CONTEXT
        assert runtime["source_sha256"]["kda_fast_state.py"] == before["runtime"]["source_sha256"]["kda_fast_state.py"]
        methods[label] = after["token_sha256_int64le"]
    save_json(COHORT / "transfer/smoke_176k.json", dict(
        utc=utc(), length=CONTEXT, protocol_sha256=build["protocol_sha256"],
        old_protocol_sha256=previous_stamp, token_sha256_by_method=methods,
        qualified_sha256=digest(new / "qualification/qualified.json"),
    ))


def command(*args):
    print(utc(), *args, flush=True)
    subprocess.run(args, cwd=COHORT, check=True)


def run():
    transfer = COHORT / "transfer"
    transfer.mkdir(exist_ok=True)
    if (COHORT / "run/kda/historical_panel_receipt.json").is_file():
        if read(COHORT / "run/kda/historical_panel_receipt.json")["historical_panel_complete"]:
            return
    parent = read(PARENT / "endpoint_protocol.json")
    units = [PARENT / "endpoints/formal" / key / "1" / label
             for key in parent["cases"] for label in parent["formal_methods"]]
    with (ROOT / "run/kda.gpu.lock").open("a+") as gpu:
        build = read(COHORT / "build.json")
        drain(gpu, units, expected_backend=build["parent_fused_backend"], status_dir=transfer)
        closed = {}
        for unit in units:
            cert = unit / "validated.json"
            if cert.exists():
                sha = digest(unit / "result.json")
                assert read(cert)["protocol_sha256"] == build["parent_protocol_sha256"]
                assert read(cert)["sha256"] == read(unit / "score.json")["result_sha256"] == sha
                closed[str(unit.relative_to(PARENT))] = sha
        if not (transfer / "parent_released.json").exists():
            save_json(transfer / "parent_released.json", dict(utc=utc(), original_256k_results=closed))
        ready = transfer / "smoke_176k.json"
        if not ready.exists():
            qualification = COHORT / "run/kda_fused/qualification"
            if not (qualification / "fixture.json").exists():
                command("bash", "kda_fused.sh", "fixture")
            command("env", "KDA_ORIGINAL_REFERENCE=1", "bash", "run.sh", "kda", "generate", "--mode", "smoke")
            if not (qualification / "qualified.json").exists():
                command("bash", "kda_fused.sh", "qualify")
            command("bash", "kda_fused.sh", "smoke")
            compare_smoke()
        else:
            assert read(ready)["protocol_sha256"] == build["protocol_sha256"]
        command("bash", "kda_fused.sh", "formal")
        command("bash", "close_panel.sh", "kda")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    action = parser.parse_args().action
    COHORT.parent.mkdir(exist_ok=True)
    with (COHORT.parent / "kda_176k.lock").open("a+") as lock:
        if not can_lock(lock):
            sys.exit("A 176K cohort command already owns the lock.")
        prepare()
        if action == "run":
            run()

