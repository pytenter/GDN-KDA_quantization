"""Load the validated LeapQuant B backends and attach target-guided 2K selection."""

import importlib.util
import os
from pathlib import Path
import sys

from common import (ASSETS, BUDGET, CONTEXT, DRAFT_SHA256, KDA_RELEASE_SHA256, SGLANG,
                    MODEL_CONFIG_SHA256, MODEL_INDEX_SHA256, digest, read, save)


def paths(model, base):
    if model == "gdn":
        prior = base / "run/gdn_leapquant_aime26_abd_20261205"
        return dict(prior=prior,
                    codec=base / "run/dual_4090_splitverify_replay_20261204.n5KCF3",
                    entry=prior / "source/formal.py",
                    table=base / "run/gdn_table1_dual4090_s123_20261206",
                    selection=base / "run/gdn_draft_budget_ablation_20261206/source",
                    protocol=base / "run/gdn/endpoint_protocol.json")
    prior = base / "leapquant-nextn-bcd-256k-20261204"
    codec = prior / "releases" / KDA_RELEASE_SHA256
    table = base / "run/ling_kda_256k_table1_s123_20261206"
    return dict(prior=prior, codec=codec, entry=codec / "formal.py", protocol=codec / "native_256k_protocol.json",
                table=table, selection=table / "source",
                stage=base / "source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745")


def configure(model, base, run, arm, evidence, gate, gpu):
    files = paths(model, base)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, STAGE0_UUID=gpu, STAGE0_MODEL=model,
                      STAGE0_SPEC_ON="1", STAGE0_SPEC_AUDIT=str(int(gate)),
                      STAGE0_SPEC_EVIDENCE=str(evidence), DUAL_GATE=str(int(gate)),
                      RIFT_ARM=("B" if arm == "B" else "D"),
                      RIFT_ACTION=("gate" if gate else "formal"),
                      SPEED_PHASE=("qual" if gate else "formal"),
                      DRAFT_HISTORY_BUDGET=str(BUDGET), DRAFT_KV_BUDGET=str(BUDGET), DRAFT_KV_POLICY="F",
                      DUAL_MODEL=model, DUAL_ARM=("full" if arm == "B" else "rift"), RIFT_TARGET_MATCH="1")
    if model == "gdn":
        os.environ["GDN_LQ_FROZEN"] = str(files["codec"])
        sys.path[:0] = [str(files["codec"]), str(base)]
    else:
        os.environ.update(LING_DEPLOY_ROOT=str(base), BCD_RUN=str(run), STAGE0_PARENT=str(base / "source/gpu2"))
        os.environ.update(FLA_DISABLE_BACKEND_DISPATCH="1", FLA_FLASH_KDA="0", FLA_TILELANG="0")
        sys.path[:0] = list(map(str, (files["codec"], base / "ops/ada", files["stage"], base / "source/gpu2")))
    old_spec = importlib.util.spec_from_file_location("verified_aime_runner", files["entry"])
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    if arm == "F":
        sys.path.insert(0, str(files["selection"]))
    return files, old


def install(model, arm, files, old, evidence, gate, *, client=False):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    counter = None
    if model == "gdn" and arm == "F":
        from gdn_selection import bind
        import draft
        from prepare_kernels import build
        import counters
        import sglang

        assert Path(draft.__file__).parent == files["selection"]
        # Align the bound with the full 81,920-token AIME protocol.
        counters.MAX_REFRESH = CONTEXT[model] // 128 + 1
        counters.SIZE = counters.HEADER.size + counters.MAX_REFRESH * counters.EVENT.size
        if client:
            counter = counters.Counter(evidence, client=True)
        indexed = evidence / "indexed-kernels"
        if not indexed.is_dir():
            build(Path(sglang.__file__).resolve().parent / "kernels/ops/attention", indexed)
        sys.path.insert(0, str(indexed))
        bind(draft)
    old.install()
    import spec_adapter
    import target

    assert Path(spec_adapter.__file__).parent == Path(target.__file__).parent == files["codec"]
    assert spec_adapter.Layer is target.LeapLayer
    if model == "kda" and arm == "F":
        import policies

        assert Path(policies.__file__).parent == files["selection"]
        policies.install("F", "qual" if gate else "formal")
        policies.bind()
        if gate:
            publish_refresh = policies.STATE.rank

            def trace(*args, **kwargs):
                result = publish_refresh(*args, **kwargs)
                save(evidence / "target-refresh.json", policies.STATE.evidence)
                return result

            policies.STATE.rank = trace
    if model == "kda" and gate:
        observe_kda_history(evidence)
    return counter


def observe_kda_history(evidence):
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.model_executor.model_runner import ModelRunner

    pointers = []
    decode = TritonAttnBackend.forward_decode
    forward = ModelRunner.forward

    def trace_decode(backend, q, k, v, layer, batch, *args, **kwargs):
        if (not backend.is_draft_runner and batch.forward_mode.is_target_verify()
                and int(layer.layer_id) == 23):
            metadata = backend.forward_metadata
            pointers.append((torch.cuda.is_current_stream_capturing(), metadata.kv_indptr, metadata.kv_indices))
            del pointers[:-4]
        return decode(backend, q, k, v, layer, batch, *args, **kwargs)

    def trace_forward(runner, batch, *args, **kwargs):
        result = forward(runner, batch, *args, **kwargs)
        receipt = evidence / "target-full-history.json"
        sample = evidence / "sample"
        if (not receipt.exists() and sample.is_file() and sample.read_text().strip() == "long"
                and not runner.is_draft_worker and batch.forward_mode.is_target_verify()):
            history = int(batch.positions[0].item())
            if history > BUDGET:
                lengths = [int(pointer[1].item()) for _, pointer, _ in pointers]
                assert result.can_run_graph and lengths == list(range(history + 1, history + 5))
                assert all(capture and indices.untyped_storage().nbytes() // indices.element_size() >= lengths[-1]
                           for capture, _, indices in pointers)
                save(receipt, dict(layer=23, history=history, causal_lengths=lengths, graph=True))
        return result

    TritonAttnBackend.forward_decode = trace_decode
    ModelRunner.forward = trace_forward


def argv(model, base, old, port):
    if model == "gdn":
        args = old.backend.flags()
        target = Path(old.backend.TARGET)
        args[args.index("--port") + 1] = str(port)
    else:
        ready = read(base / "ops/models-ready.json")
        target, draft = Path(ready["target"]), Path(ready["draft"])
        assert ready["draft_sha256"] == digest(draft / "model-mtp.safetensors") == DRAFT_SHA256
        args = list(read(base / "source/gpu2/run/kda_cuda_graph/qualification/runtime.json")["common_server_args"])
        assert "--enable-deterministic-inference" in args
        for flag, value in (("--context-length", CONTEXT[model]), ("--max-total-tokens", CONTEXT[model]),
                            ("--mem-fraction-static", "0.82")):
            args[args.index(flag) + 1] = str(value)
        args += ["--model-path", str(target), "--host", "127.0.0.1", "--port", str(port),
                 "--chunked-prefill-size", "-1", "--max-prefill-tokens", "4096", "--stream-interval", "64",
                 "--speculative-algorithm", "NEXTN", "--speculative-draft-model-path", str(draft),
                 "--speculative-num-steps", "3", "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
                 "--speculative-accept-threshold-single", "1.0", "--speculative-accept-threshold-acc", "1.0"]
    assert digest(target / "model.safetensors.index.json") == MODEL_INDEX_SHA256[model]
    assert digest(target / "config.json") == MODEL_CONFIG_SHA256[model]
    assert "--disable-radix-cache" in args and "--disable-cuda-graph" not in args
    return args, target


def runtime_env(model, base):
    cuda = ASSETS / "toolchains/ling-aime26-cuda-12.8"
    cc = ASSETS / ".conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc"
    cxx = cc.with_name("x86_64-conda-linux-gnu-g++")
    pythonpath = [SGLANG / "python"]
    if model == "gdn":
        pythonpath.append(base)
    else:
        pythonpath.append(base / "source/gpu2")
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2" if model == "gdn" else "1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               TRITON_F32_DEFAULT="ieee", SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="1", CUDA_HOME=str(cuda),
               CC=str(cc), CXX=str(cxx), CUDAHOSTCXX=str(cxx), NVCC_CCBIN=str(cc if model == "gdn" else cxx),
               PATH=f"{ASSETS}/.conda/envs/ling-sglang-aime26/bin:{cuda}/bin:{os.environ['PATH']}",
               PYTHONPATH=":".join(map(str, pythonpath)))
    if model == "kda":
        env.update(XDG_CACHE_HOME=str(base / "cache"), HF_HOME=str(base / "cache/hf"),
                   TRITON_CACHE_DIR=str(base / "cache/triton"), CUDA_CACHE_PATH=str(base / "cache/cuda"),
                   FLASHINFER_WORKSPACE_BASE=str(base / "cache/flashinfer"))
    return env
