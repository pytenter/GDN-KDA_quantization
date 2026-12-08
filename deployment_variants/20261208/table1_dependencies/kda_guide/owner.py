"""Run each site independently, taking over the existing GPU lease after the four ordinary arms."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import time
import traceback

from archive import BASE, FP, FP_RELEASE, LQ, LQ_RELEASE, digest, load, verified_protocol
from ledger import OLD, PYTHON, ROOT, SPECULATIVE, historical, save, table_plan, unit, utc, verified_score

CUDA = Path("/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8")
SG = Path("/srv/recurrent-assets/src/sglang-v0.5.19/python")
CC = Path("/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc")
CXX = CC.with_name(CC.name[:-3]+"g++")
STAGE = BASE/"source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
BCD = BASE/"leapquant-nextn-bcd-256k-20261204/releases/76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8"


def ready(gpu):
    out = subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert out == gpu
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
    return not apps.strip()


def env_for(slot,mode,phase,gpu,destination):
    return dict(os.environ, TABLE1_KDA_SLOT=slot, TABLE1_KDA_MODE=mode,TABLE1_KDA_PHASE=phase,
        CUDA_VISIBLE_DEVICES=gpu, STAGE0_UUID=gpu, STAGE0_MODEL="kda", STAGE0_SPEC_ON="1",
        STAGE0_SPEC_AUDIT=str(int(phase=="gate")), STAGE0_SPEC_EVIDENCE=str(destination),
        STAGE0_PARENT=str(BASE/"source/gpu2"), RIFT_ARM="D" if mode=="native_f2048" else "B",
        RIFT_ACTION="gate" if phase=="gate" else "formal", RIFT_TARGET_MATCH="1",
        BCD_RUN=str(ROOT), LING_DEPLOY_ROOT=str(BASE), DUAL_GATE=str(int(phase=="gate")),
        DRAFT_HISTORY_BUDGET="2048", RECURRENT_STUDY_ASSETS="/srv/recurrent-assets", PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TRITON_F32_DEFAULT="ieee", FLA_DISABLE_BACKEND_DISPATCH="1", FLA_FLASH_KDA="0", FLA_TILELANG="0",
        SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="1", CUDA_HOME=str(CUDA), CC=str(CC), CXX=str(CXX),
        CUDAHOSTCXX=str(CXX), NVCC_CCBIN=str(CXX), PATH=f"{PYTHON.parent}:{CUDA}/bin:{os.environ['PATH']}",
        PYTHONPATH=":".join(str(p) for p in (ROOT/"source", BASE/"ops/ada",STAGE,BCD,BASE/"source/gpu2",SG)),
        XDG_CACHE_HOME=str(BASE/"cache"),HF_HOME=str(BASE/"cache/hf"),TRITON_CACHE_DIR=str(BASE/"cache/triton"),
        CUDA_CACHE_PATH=str(BASE/"cache/cuda"),FLASHINFER_WORKSPACE_BASE=str(BASE/"cache/flashinfer"))


def check_sources():
    subprocess.run(["sha256sum","-c","--quiet","SOURCE_SHA256SUMS"],cwd=ROOT,check=True)
    for release in (FP/"releases"/FP_RELEASE, LQ/"releases"/LQ_RELEASE, BCD):
        sums = release/"SHA256SUMS"
        assert digest(sums)==release.name
        subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=release,check=True)
    native = {"spec_adapter.py":"4ec64167bd704dbd56a03ef1a63621020d9262b9b582f73840fd2526860a0513",
              "kda_window.py":"6785e1eafc36bc431ea147aef12fadd598506d3e1777c3fc8cead6872cdc3f63",
              "window_kernel.py":"8785d7f9b97e65bc8b876dba820da526d046167a51a1fd721acf3854d5e06295"}
    for path, sha in native.items():
        assert digest(STAGE/path)==sha, path
    paths = [SG/"sglang"/p for p in ("srt/layers/attention/triton_backend.py",
             "srt/speculative/eagle_worker_v2.py","srt/model_executor/model_runner.py")]
    paths += [BASE/"ops/ada/host55_router.py",*(STAGE/name for name in native),
              BCD/"formal.py", BASE/"source/gpu2/kda_fast_state.py",
              BASE/"source/gpu2/run/kda/fit/masks_frozen.json"]
    return {str(p):digest(p) for p in paths}


def phase(slot,gpu,mode,operation,lease):
    attempts = ROOT / "attempts"
    attempt = Path(mkdtemp(prefix=f"{mode}.{operation}.",dir=attempts))
    env = env_for(slot,mode,operation,gpu,attempt)
    assert ready(gpu)
    argv = [str(PYTHON),"-B","-u",str(ROOT/"source/spec_run.py")]
    with (attempt/"worker.log").open("x") as log, subprocess.Popen(
            argv, cwd=BASE/"source/gpu2", env=env, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=(lease.fileno(),)) as process:
        save(attempt/"launch.json",dict(slot=slot,mode=mode,phase=operation,gpu=gpu,argv=argv,
             pid=process.pid,source_sha256=digest(ROOT/"SOURCE_SHA256SUMS"),started=utc()))
        save(ROOT/"current.json",dict(slot=slot,gpu=gpu,mode=mode,phase=operation,attempt=str(attempt),
             pid=process.pid,updated=utc()))
        result = process.wait()
    for _ in range(60):
        if ready(gpu):
            break
        time.sleep(2)
    assert ready(gpu), f"GPU {gpu} did not become idle after worker {process.pid} exited ({result})"
    (attempt/"exit.code").write_text(f"{result}\n")
    save(attempt/"exit.json",dict(returncode=result,popen_wait=True,released_gpu=True,
         log_sha256=digest(attempt/"worker.log"),ended=utc()))
    if result or not (attempt/"qualified.json").is_file() or (
            operation=="formal" and not (attempt/"complete.json").is_file()):
        raise RuntimeError(f"{mode} {operation} failed ({result}): {attempt/'worker.log'}")
    if operation=="gate":
        pending=attempts/f"{mode}.gate.pending"
        pending.write_text(str(attempt)+"\n")
        pending.replace(attempts/f"{mode}.gate.current")


def gate_exists(slot,gpu,mode):
    marker=ROOT/"attempts"/f"{mode}.gate.current"
    if not marker.is_file():
        return False
    attempt=Path(marker.read_text().strip())
    launch=load(attempt/"launch.json")
    qual=load(attempt/"qualified.json")
    exit_=load(attempt/"exit.json")
    return (qual["passed"] and qual["mode"]==mode and qual["gpu"]==gpu and launch["slot"]==slot
            and launch["source_sha256"]==digest(ROOT/"SOURCE_SHA256SUMS")
            and exit_["popen_wait"] and exit_["released_gpu"] and exit_["returncode"]==0)


def ordinary_gap(slot):
    prior=historical(slot)
    save(ROOT/"verified-ordinary.json",prior)
    return prior


def wait_for_turn(slot,gpu,lease,own):
    repaired = False
    while True:
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            save(ROOT/"current.json",dict(slot=slot,gpu=gpu,phase="waiting_for_four_ordinary_arms",updated=utc()))
            time.sleep(20)
            continue
        if not ready(gpu):
            fcntl.flock(lease,fcntl.LOCK_UN)
            save(ROOT/"current.json",dict(slot=slot,gpu=gpu,phase="waiting_for_idle_gpu",updated=utc()))
            time.sleep(20)
            continue
        prior=ordinary_gap(slot)
        if not prior["gaps"]:
            assert len(prior["rows"])==120
            return
        # The ordinary driver writes the real exit receipt just after releasing its shared lock.
        if prior["old_exit"] is None:
            fcntl.flock(lease,fcntl.LOCK_UN)
            save(ROOT/"current.json",dict(slot=slot,gpu=gpu,phase="waiting_for_ordinary_owner_receipt",updated=utc()))
            time.sleep(10)
            continue
        if repaired:
            raise RuntimeError("The previous ordinary runner still has gaps after one targeted resume")
        fcntl.flock(lease,fcntl.LOCK_UN)
        repaired=True
        arms=sorted({row["config"] for row in prior["gaps"]})
        save(ROOT/"current.json",dict(slot=slot,gpu=gpu,phase="resuming_missing_ordinary_cases",modes=arms,updated=utc()))
        with (own/"ordinary-resume.log").open("x") as log:
            child=subprocess.run(["bash","source/owner.sh",slot,"1","formal",*arms],
                                 cwd=OLD,stdout=log,stderr=subprocess.STDOUT)
        save(own/"ordinary-resume-exit.json",dict(returncode=child.returncode,modes=arms,utc=utc()))
        if child.returncode:
            raise RuntimeError(f"Ordinary resume failed: {own/'ordinary-resume.log'}")


def main(slot):
    gpu=table_plan()["slots"][slot]["gpu"]
    (ROOT/"attempts").mkdir(exist_ok=True)
    with (ROOT/"attempts/owner.lock").open("a") as lock, (BASE/"ops/gpu-check.lock").open("a") as lease:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        own=Path(mkdtemp(prefix=f"owner-{slot}.",dir=ROOT/"attempts"))
        save(own/"identity.json",dict(slot=slot,gpu=gpu,pid=os.getpid(),started=utc()))
        try:
            save(own/"dependencies.json",check_sources())
            wait_for_turn(slot,gpu,lease,own)
            save(own/"handoff.json",dict(slot=slot,gpu=gpu,ordinary_verified=120,idle=True,utc=utc()))
            failures={}
            for mode in SPECULATIVE:
                try:
                    if not gate_exists(slot,gpu,mode):
                        if mode=="native_f2048":
                            assert gate_exists(slot,gpu,"native_full")
                        phase(slot,gpu,mode,"gate",lease)
                except Exception:
                    failures[mode]=traceback.format_exc()
                    save(own/"failure.json",failures)
            protocol=verified_protocol()
            for mode in SPECULATIVE:
                if mode in failures:
                    continue
                try:
                    assigned=table_plan()["slots"][slot]["jobs"][mode]
                    for q,seed in assigned:
                        path=unit(mode,q,seed)
                        if (path/"result.json").is_file() and not (path/"score.json").is_file():
                            subprocess.run([str(PYTHON),"-B",str(ROOT/"source/ledger.py"),"score",slot,mode,q,str(seed)],
                                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
                    if any(not (unit(mode,q,seed)/"score.json").is_file() for q,seed in assigned):
                        phase(slot,gpu,mode,"formal",lease)
                    for q,seed in assigned:
                        verified_score(unit(mode,q,seed),slot,mode,q,seed,protocol)
                except Exception:
                    failures[mode]=traceback.format_exc()
                    save(own/"failure.json",failures)
            result=dict(slot=slot,gpu=gpu,phase="incomplete" if failures else "closed",
                        failed_modes=sorted(failures),owner=str(own),ended=utc())
        except Exception:
            save(own/"controller-error.json",dict(traceback=traceback.format_exc(),utc=utc()))
            result=dict(slot=slot,gpu=gpu,phase="controller_failed",owner=str(own),ended=utc())
        save(own/"result.json",result)
        save(ROOT/"current.json",result)
        return int(result["phase"]!="closed")


if __name__=="__main__":
    raise SystemExit(main(sys.argv[1]))
