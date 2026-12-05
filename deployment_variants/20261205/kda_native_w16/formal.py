"""Run the ordinary Ling 0C decoder with a 256 Ki-token context on its assigned card."""
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = Path(os.environ["STAGE0_PARENT"])
OUT = Path(os.environ["STAGE0_OUT"])
CAMPAIGN = OUT.parent
HOST_ROOT = PARENT.parent
CPU_ROOT = CAMPAIGN / "canonical60"
sys.path[:0] = [str(HERE), str(PARENT), str(HOST_ROOT / "graph"), str(HOST_ROOT / "control")]

import torch
import ling_bench  # Import the per-card 256K entry before the parent graph runner.
import audit
import generate
import graph_run
import host55_graph_start as routing
import kda_fast_state
from endpoint_protocol import content_sha
from kda_window import DenseReference, KdaWindow
from study import digest, read, save_json


class WindowBank:
    codec = KdaWindow

    def __init__(self, model, method, fit):
        super().__init__(model, method, fit)
        assert method.label == "I8" and method.basis == "I"
        self.compact = {i: self.codec(self.parts[i], self.basis[i]) for i in model.layers}
        assert all(c.basis == "I" and c.n == 0 and c.width == 16 for c in self.compact.values())

    def hook(self, name, fn, dispatcher, kw):
        if name == "extend":
            self.compact[self.layer].window.reset()
        result = super().hook(name, fn, dispatcher, kw)
        if name == "extend":
            saved = self.values[self.layer]
            assert saved.codes.dtype == torch.int8 and saved.scale.dtype == torch.float32
            self.first[self.layer, "prefill"]["window"] = self.compact[self.layer].window.memory()
        return result

    def __exit__(self, typ, value, tb):
        try:
            super().__exit__(typ, value, tb)
        finally:
            if typ is None:
                assert all(int(c.window.clock.item()) == self.reads[i] for i, c in self.compact.items())


class EagerReference(WindowBank, kda_fast_state.FusedBank):
    codec = DenseReference


class Production(WindowBank, graph_run.GraphBank):
    pass


def fixed(bank):
    def replay(wrapper, tokenizer, model, fit, method, ids):
        return audit.fixed(wrapper, tokenizer, model, fit, method, bank, ids)
    return replay


def qualify(wrapper, tokenizer, model, fit, runtime):
    assert runtime["context_length"] == runtime["model_context_length"] == runtime["max_total_tokens"] == 262144
    assert runtime["actual_max_tokens"] >= 262144
    assert runtime["graph_batch_size"] == 1 and runtime["gpu"] == audit.UUID
    model.graph_wrapper = wrapper
    save_json(OUT / "runtime.json", runtime)
    audit.qualify(wrapper, tokenizer, model, fit, runtime, fixed(EagerReference), fixed(Production))
    old_out = HOST_ROOT / "stage0-w16-20261203" / OUT.name
    old = read(old_out / "positions.json")
    new = read(OUT / "positions.json")
    assert old["token_ids_sha"] == new["token_ids_sha"] and old["document_sha"] == new["document_sha"]
    assert read(old_out / "qualified.json")["positions_sha256"] == digest(old_out / "positions.json")
    a, b = old["positions"]["0C"], new["positions"]["0C"]
    assert len(a) == len(b) == 34
    mismatches = [x["step"] for x, y in zip(a, b) if x != y]
    save_json(OUT / "paired_176k_fixed_tokens.json", dict(
        positions=len(a), differing_positions=mismatches, old_sha256=digest(old_out / "positions.json"),
        new_sha256=digest(OUT / "positions.json"), same_device=runtime["gpu"], document=new["document"]))
    print("256K vs 176K held-out fixed-token comparison:", len(a), "positions, differences:", mismatches, flush=True)


def main():
    assert OUT.name in ("gpu2", "gpu3") and OUT.name == PARENT.name
    assert Path(ling_bench.__file__).resolve() == HERE / "ling_bench.py"
    assert graph_run.ling is ling_bench.ling
    assert torch.cuda.device_count() == 1
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert "GPU-" + uuid == audit.UUID == os.environ["CUDA_VISIBLE_DEVICES"]
    audit.LABELS = {"I8": "0C"}
    protocol = read(OUT / "endpoint_protocol.json")
    assert digest(OUT / "endpoint_protocol.json") == digest(CPU_ROOT / "run/kda/endpoint_protocol.json")
    assert len(protocol["cases"]) == 30 and protocol["formal_seeds"] == [1, 2]
    ordered = read(CAMPAIGN / "assignment.json")["slots"][OUT.name]
    rows = [(protocol["cases"][q], "I8", seed) for q, seed in ordered]
    assert len(rows) == len(set(map(tuple, ordered))) == 30
    backend = routing.backend(graph_run.backend)
    # The original fused and graph certificates describe the parent at 176K.
    # Bind the effective 256K loader, code and protocol to this run's own identity.
    sources = {name: digest(HERE / name) for name in
               ("ling_bench.py", "formal.py", "launch.py", "audit.py", "fixture.py", "window_kernel.py", "kda_window.py")}
    backend["parent_176k_graph_backend_id"] = backend["backend_id"]
    backend["cohort_source_sha256"] = sources
    backend["cohort_protocol_sha256"] = digest(OUT / "endpoint_protocol.json")
    backend["backend_id"] = "ling-0C-256k-" + content_sha(dict(
        parent=backend["parent_176k_graph_backend_id"], sources=sources, protocol=backend["cohort_protocol_sha256"]))
    # A crash between atomic validation and CPU scoring can leave a valid unscored unit.
    for cert in (OUT / "endpoints/formal").glob("*/*/0C/validated.json"):
        if not (cert.parent / "score.json").exists():
            subprocess.run(["bash", str(CPU_ROOT / "run.sh"), "kda", "score", "--record", str(cert)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
    with torch.inference_mode(), graph_run.delayed_graph_startup(), patch.object(
            ling_bench, "generate_verified", audit.verified), patch.object(generate, "ROOT", CPU_ROOT):
        graph_run.ling("formal", rows, bank_type=Production, prepare=qualify, metadata=backend, output_base=OUT)


if __name__ == "__main__":
    main()
