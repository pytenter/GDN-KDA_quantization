"""Adapt Table 1 to new prompts while retaining its model, kernels and decoding."""
from argparse import ArgumentParser
from contextlib import ExitStack
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

from protocol import (DATASETS, NAMES, SEED, STOPS, TABLE_LOCK, digest, final_text, gpqa_answer, read,
                      sampling, save, slot_cases, table_paths, target_path, token_hash, utc)


class Run:
    def __init__(self):
        self.model, self.site, self.task = (os.environ[f"BENCH_{key}"] for key in ("MODEL", "SITE", "TASK"))
        self.base, self.root, self.attempt = (Path(os.environ[f"BENCH_{key}"]) for key in ("BASE", "RUN", "ATTEMPT"))
        self.mode = int(os.environ["BENCH_MODE"])
        self.gate = os.environ.get("BENCH_GATE") == "1"
        self.gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        self.samplers = sampling(self.model, self.task)
        self.prepared = self.root / "data" / f"{self.model}-{self.task}.json"
        self.inputs = read(self.prepared)
        self.table, self.release, _ = table_paths(self.model, self.base)
        self.max_prompt = self.inputs["max_prompt_tokens"]
        self.context = 262144 if self.model == "kda" else max(82432, (self.max_prompt + 81920 + 255) // 256 * 256)
        self.cases = slot_cases(self.model, self.site, self.inputs["cases"])
        self.port = 34850 + (int(self.site) if self.model == "gdn" else 2)
        assert self.inputs["task"] == self.task and self.inputs["model"] == self.model
        assert len(self.inputs["cases"]) == DATASETS[self.task]["size"]

    def manifest(self, **actual):
        data = dict(model=self.model, site=self.site, task=self.task, configuration=self.mode,
                    label=NAMES[self.mode-1], seed=SEED, sample=self.samplers, context=self.context,
                    max_prompt_tokens=self.max_prompt, gpu_uuid=self.gpu, table_lock_sha256=TABLE_LOCK,
                    table_source_release=self.release.name, dataset=DATASETS[self.task],
                    prepared_sha256=digest(self.prepared), tokenizer=self.inputs["tokenizer"],
                    adapter_sha256=digest(Path(__file__)), protocol_sha256=digest(Path(__file__).with_name("protocol.py")),
                    scope="gate" if self.gate else "formal", launched=utc(), **actual)
        save(self.attempt / "manifest.json", data, exclusive=True)

    def tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(target_path(self.model, self.base), local_files_only=True,
                                             trust_remote_code=self.model == "kda")

    def adjust_flags(self, flags):
        result = list(flags)
        for key, value in (("--context-length", self.context), ("--max-total-tokens", self.context),
                           ("--port", self.port)):
            result[result.index(key) + 1] = str(value)
        if "--max-prefill-tokens" in result:
            i = result.index("--max-prefill-tokens") + 1
            result[i] = str(max(int(result[i]), self.max_prompt))
        assert "--disable-radix-cache" in result
        return result

    def cases_run(self, produce):
        if self.gate:
            return
        tokenizer = self.tokenizer()
        gold = read(self.root / "data" / "gpqa-gold.json") if self.task == "gpqa" else {}
        manifest = self.attempt / "manifest.json"
        manifest_sha = digest(manifest)
        stops = STOPS[self.model]
        total = 0
        for case in self.cases:
            cap, ids = case["cap"], case["ids"]
            assert token_hash(ids) == case["prompt_sha"]
            assert cap == (262144 - len(ids) - 512 if self.model == "kda" else 81920)
            assert cap + len(ids) <= self.context
            directory = self.root / "cases" / self.model / self.task / str(self.mode) / case["id"] / "1"
            directory.mkdir(parents=True, exist_ok=True)
            result = directory / "result.json"
            key = dict(model=self.model, task=self.task, configuration=self.mode, dataset=DATASETS[self.task],
                       question_id=case["question_id"], case=case["id"], seed=SEED, prompt_tokens=len(ids),
                       output_budget=cap, input_sha256=case["prompt_sha"], frozen_table_sha256=TABLE_LOCK,
                       prepared_sha256=digest(self.prepared))
            if not result.exists():
                save(self.attempt / "current.json", dict(case=case["id"], started=utc()))
                progress = self.attempt / "progress" / case["id"]
                progress.mkdir(parents=True, exist_ok=True)
                print("GENERATING", self.model, self.task, self.mode, case["id"], flush=True)
                try:
                    generated = produce(case, progress)
                    tokens = generated["output_ids"]
                    assert 0 < len(tokens) <= cap and not any(t in stops for t in tokens[:-1])
                    stop = "eos" if tokens[-1] in stops else "length"
                    assert stop == "eos" or len(tokens) == cap
                    assert generated.get("requested_seed", SEED) == SEED
                    raw = tokenizer.decode(tokens[:-1] if stop == "eos" else tokens, skip_special_tokens=False)
                    answer_text = final_text(raw)
                    answer = gpqa_answer(answer_text) if self.task == "gpqa" else answer_text
                    evidence = {name: value for name, value in generated.items()
                                if name not in ("output_ids", "raw_text", "raw_text_with_special")}
                    row = dict(**key, site=self.site, gpu_uuid=self.gpu, stop=stop, generated_tokens=len(tokens),
                               output_ids=tokens, output_sha256=token_hash(tokens), final_answer=answer,
                               thinking_closed="</think>" in raw, actual_sampling=self.samplers,
                               manifest_sha256=manifest_sha, attempt=str(self.attempt), engine_evidence=evidence)
                    save(result, row, exclusive=True)
                except Exception as exc:
                    save(self.attempt / "failure.json", dict(case=case["id"], status="infrastructure_failure",
                                                            error=repr(exc), time=utc()))
                    raise
            row = read(result)
            assert all(row[k] == v for k, v in key.items()), result
            assert row["output_sha256"] == token_hash(row["output_ids"])
            assert digest(Path(row["attempt"]) / "manifest.json") == row["manifest_sha256"]
            if self.task == "gpqa":
                answer = row["final_answer"]
                save(directory / "score.json", dict(result_sha256=digest(result), answer=answer,
                                                   correct=answer == gold[case["id"]],
                                                   status="scored" if answer else "invalid_model_answer",
                                                   gold=gold[case["id"]]), exclusive=True)
            (self.attempt / "current.json").unlink(missing_ok=True)
            total += 1
            print("VALIDATED", self.model, self.task, self.mode, case["id"], flush=True)
        save(self.attempt / "complete.json", dict(generated=total, expected=len(self.cases), time=utc()), exclusive=True)


def load_source(name, origin):
    spec = importlib.util.spec_from_file_location(name, origin)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    return entry


def kda_ar(run):
    old = run.base / "run/ling_kda_256k_ordinary_s123_20261205/source"
    import ordinary
    import run_common
    assert Path(ordinary.__file__).resolve() == old / "ordinary.py"
    argv, base_runtime_sha = run_common.common_args()

    def manifest(protocol, args, reference, sources, source_sha, **fields):
        for key in ("temperature", "top_p", "top_k", "repetition_penalty"):
            assert protocol["sampler"][key] == run.samplers[key]
        assert protocol["sampler"]["EOS"] == STOPS["kda"][0]
        run.manifest(argv=args, historical_runtime_sha256=reference, upstream_sources=sources,
                     historical_sampler=protocol["sampler"], **fields)

    def cases(protocol, source_sha, produce):
        assert read(run.attempt / "qualified.json")["passed"]
        run.cases_run(lambda row, dest: produce(row, SEED, dest))

    with patch.object(ordinary, "manifest", manifest), patch.object(ordinary, "run_jobs", cases),             patch.object(ordinary, "common_args", lambda: (run.adjust_flags(argv), base_runtime_sha)):
        ordinary.main()


def gdn_ar(run):
    import torch

    sys.path[:0] = [str(run.base / "gdn_cuda_graph"), str(run.base)]
    import gdn_graph

    origin = run.base / "gdn_cuda_graph/gdn_sglang_graph.py"
    frozen = read(run.base / "run/gdn_table1_dual4090_s123_20261206/dependencies.json")
    assert digest(origin) == frozen[str(origin)]
    before = 'assert torch.cuda.device_count()==1 and "283734e9" in str(torch.cuda.get_device_properties(0).uuid)'
    after = ('assert torch.cuda.device_count() == 1 and '
             '("GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")) == __checked_gpu')
    source = origin.read_text()
    assert source.count(before) == 1
    entry = ModuleType("bench_gdn_ordinary_entry")
    entry.__file__ = str(origin)
    entry.__dict__["__checked_gpu"] = run.gpu
    exec(compile(source.replace(before, after), str(origin), "exec"), entry.__dict__)
    original_arguments = entry.arguments
    sampler = entry.official()
    for name, value in run.samplers.items():
        setattr(sampler, name.upper(), value)
    mode = ("FP", "I8", "DAMP16")[run.mode - 1]

    def finish(kind, scope, jobs, runtime, produce, output_base):
        assert runtime["gpu"] == run.gpu and runtime["actual_max_tokens"] >= run.context
        assert runtime["graph_batch_size"] == 1 and kind == "gdn" and scope == "formal"
        run.manifest(runtime=runtime, codec_mode=mode, sampler_order="presence before temperature, top-k, then top-p")
        run.cases_run(lambda case, dest: produce(case, mode, SEED, case["cap"], dest))

    with ExitStack() as patches, torch.inference_mode():
        for obj, name, value in (
                (entry, "arguments", lambda protocol: run.adjust_flags(original_arguments(protocol))),
                (entry, "official", lambda: sampler), (entry, "generate_verified", finish),
                (entry, "define_jobs", lambda *args: ()),
                (gdn_graph, "admitted", lambda *_: None),
                (gdn_graph, "output_base", lambda *_: run.root)):
            patches.enter_context(patch.object(obj, name, value))
        entry.main("formal", [mode], None, [SEED])


def backend_setup(run, *, subprocess_child=False):
    sys.path.insert(0, str(run.release))
    import backend

    backend.CONTEXT[run.model] = run.context
    arm = ("A", "B", "F")[run.mode - 4]
    if arm == "A":
        assert run.model == "gdn"
        files = backend.paths(run.model, run.base)
        os.environ.update(STAGE0_UUID=run.gpu, STAGE0_MODEL="gdn", STAGE0_SPEC_ON="0", STAGE0_SPEC_AUDIT="0",
                          STAGE0_SPEC_EVIDENCE=str(run.attempt), DUAL_MODEL="gdn", DUAL_ARM="leap",
                          DUAL_GATE="0", RIFT_ARM="A", RIFT_ACTION="formal", GDN_LQ_FROZEN=str(files["codec"]))
        sys.path[:0] = [str(files["codec"]), str(run.base)]
        old = load_source("table1_lq_ar", files["entry"])
    else:
        files, old = backend.configure(run.model, run.base, run.root, arm, run.attempt, run.gate, run.gpu)
    if run.model == "gdn":
        old.backend.CAPACITY = run.context
    if subprocess_child:
        backend.install(run.model, arm, files, old, run.attempt, run.gate)
    return backend, files, old, arm


def serve(run):
    import sglang
    import torch
    from sglang.srt.server_args import ServerArgs

    backend, files, old, arm = backend_setup(run)
    actual = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (actual.major, actual.minor) == (8, 9)
    assert "GPU-" + str(actual.uuid).removeprefix("GPU-") == run.gpu
    assert (torch.__version__, sglang.__version__) == ("2.9.1+cu128", "0.5.19")
    argv, target = backend.argv(run.model, run.base, old, run.port)
    argv = run.adjust_flags(argv)
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    config = ServerArgs.from_cli_args(parser.parse_args(argv))
    assert config.tp_size == 1 and (config.speculative_algorithm == "NEXTN") == (arm != "A")
    assert getattr(config, "disable_cuda_graph", False) is False
    run.manifest(argv=argv, target=str(target), draft_history={"A": None, "B": "full", "F": 2048}[arm],
                 codec_sha256=digest(files["codec"] / "leap_codec.py"),
                 step_sha256=digest(files["codec"] / "window_kernel.py"),
                 verifier_sha256=digest(files["codec"] / "spec_adapter.py"), torch=torch.__version__,
                 sglang=sglang.__version__)
    backend.install(run.model, arm, files, old, run.attempt, run.gate, client=True)
    engine = sglang.Engine(server_args=config)
    sampler = dict(run.samplers, EOS=STOPS[run.model][0])

    def generate(case, dest, cap=None, *, smoke=False):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "prompt-length.txt").write_text(f"{len(case['ids'])}\n")
        pointer = run.attempt / "current-unit"
        pointer.write_text(str(dest) + "\n")
        count = case["cap"] if cap is None else cap
        try:
            if run.model == "gdn":
                ids, timing = old.generate(engine, case, SEED, list(STOPS[run.model]), sampler, dest / "progress.json",
                                           cap=count, hold_eos=smoke)
            else:
                ids, timing = old.generate(engine, case, sampler, SEED, count, dest / "progress.json", check_budget=smoke)
            return dict(output_ids=ids, **timing)
        finally:
            pointer.unlink(missing_ok=True)

    try:
        shortest = min(run.inputs["cases"], key=lambda case: len(case["ids"]))
        longest = max(run.inputs["cases"], key=lambda case: len(case["ids"]))
        warm = generate(shortest, run.attempt / "smoke", 48, smoke=True)
        (run.attempt / "warmed").touch()
        proof = generate(longest, run.attempt / "max-prompt-smoke", 64, smoke=True)
        info = engine.get_server_info()
        assert int(info["context_length"]) == run.context
        assert int(info["max_total_num_tokens"]) >= run.context >= len(longest["ids"]) + longest["cap"]
        import common as frozen_common
        physical = read(run.attempt / "physical.json")
        if arm == "A":
            old.check_graph()
        else:
            frozen_common.physical_receipt(run.model, physical)
        if run.model == "gdn" and run.samplers["presence_penalty"] and arm != "A":
            assert read(run.attempt / "presence.json")["presence"] == run.samplers["presence_penalty"]
        save(run.attempt / "new-input-qualified.json",
             dict(passed=True, max_prompt_tokens=len(longest["ids"]), capacity=run.context,
                  physical_sha256=digest(run.attempt / "physical.json"),
                  short_output_sha256=token_hash(warm["output_ids"]), long_output_sha256=token_hash(proof["output_ids"]),
                  draft_verify_rounds=proof["engine_meta"].get("spec_verify_ct"),
                  sampling_options=proof["sampling_params"]), exclusive=True)
        if run.gate:
            assert run.model == "kda" and run.task == "gpqa"
            upstream = load_source("table1_spec_worker", run.release / "worker.py")
            inputs = dict(sampler=sampler, cases={"aime26_01": shortest, "aime26_30": shortest})
            original_request = upstream.request
            with patch.object(upstream, "SEEDS", (SEED,)),                     patch.object(upstream, "request", lambda engine, entry, model, case, seed, settings, cap, evidence,
                                 dest, smoke: original_request(engine, entry, model, case, SEED, settings, cap,
                                                               evidence, dest, smoke=smoke)):
                upstream.qualify(engine, old, dict(model=run.model, site=run.site, arm=arm, phase="gate", gpu=run.gpu),
                                 inputs, run.root, run.attempt)
        else:
            run.cases_run(generate)
    finally:
        engine.shutdown()


def main():
    run = Run()
    if run.model == "kda" and run.mode <= 4:
        kda_ar(run)
    elif run.model == "gdn" and run.mode <= 3:
        gdn_ar(run)
    else:
        serve(run)


if __name__ == "__mp_main__" and os.environ.get("BENCH_MODEL"):
    run = Run()
    if run.mode >= (4 if run.model == "gdn" else 5):
        backend_setup(run, subprocess_child=True)
elif __name__ == "__main__":
    main()
