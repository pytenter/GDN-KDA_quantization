"""Run the separately labelled LS-scale child of the deployed GDN graph backend."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = Path("/srv/recurrent-rental/gdn-three-20261202")
SLOT = ROOT / "deployed/slot0"
OUT = ROOT / "supplemental-row-ls-20261203/results"
sys.path[:0] = [str(HERE), str(SLOT / "gdn_cuda_graph"), str(SLOT)]

import torch
import gdn_sglang as eager
import gdn_sglang_graph as entry
import gdn_graph as graph
import gdn_fast_state as previous
import ls_codec
from endpoint_protocol import content_sha, ints_sha
from generate import generate_verified
from mixed import Packed, gather_rows
from plans import methods
from study import digest, panel, read, save_json

PLAN = read(HERE / "plan.json")


def identify(parent):
    graph.admitted(parent, "formal")
    assert parent["protocol_sha256"] == PLAN["parent_protocol"]
    assert digest(previous.__file__) == PLAN["parent_kernel"]
    assert digest(ls_codec.__file__) == PLAN["derived_kernel"]
    sources = read(HERE / "manifest.json")
    for name, sha in sources.items():
        assert digest(HERE / name) == sha, name
    return dict(parent_graph_backend=parent["backend_id"], parent_gpu=parent["gpu"],
                checkpoint=parent["weight_index_sha256"], masks=parent["masks_sha256"],
                schedule_sha256=digest(HERE / "plan.json"), supplement_files=sources,
                deployed_kernel_sha256=digest(ls_codec.__file__))


def compare_pack(value, old, logical, part):
    assert value.high.dtype == torch.float16 and value.codes.dtype == torch.int8
    assert value.scale.dtype == torch.float32 and value.memory() == old.memory()
    assert torch.equal(value.high, old.high) and torch.equal(value.codes, old.codes)
    low = gather_rows(logical, part.low).double()
    codes = value.codes.double()
    denominator = codes.square().sum(1, keepdim=True)
    optimum = torch.where(denominator > 0, (low * codes).sum(1, keepdim=True) /
                          denominator.clamp_min(1), old.scale.double())
    torch.testing.assert_close(value.scale.double(), optimum, rtol=2e-6, atol=1e-19)
    assert torch.isfinite(value.high).all() and (value.scale > 0).all()
    err = (low - codes * value.scale.double()).square().sum(1)
    before = (low - codes * old.scale.double()).square().sum(1)
    assert (err <= before + 1e-12 * (low.square().sum(1) + 1e-15)).all()
    return float((value.scale.double() - optimum).abs().max().item())


class AuditState(ls_codec.LayerState):
    """Compare original and candidate code paths from identical state and logits inputs."""
    stats = None

    def prefill(self, native_vk):
        super().prefill(native_vk)
        native = previous.LayerState(self.part, self.basis, self.hadamard)
        native.prefill(native_vk)
        logical = self.hadamard.T @ native_vk[0].transpose(-1, -2)
        difference = compare_pack(self.packed, native.packed, logical, self.part)
        self.stats["prefill_checks"] += 1
        self.stats["max_abs_scale_vs_fp64"] = max(self.stats["max_abs_scale_vs_fp64"], difference)

    def decode(self, *args, **kwargs):
        assert not kwargs
        native = previous.LayerState(self.part, self.basis, self.hadamard)
        native.packed = Packed(**{k: v.clone() for k, v in vars(self.packed).items()})
        old_out, old_state = native.decode(*args, trace=True)
        out, state = super().decode(*args, trace=True)
        assert torch.equal(out, old_out) and torch.equal(state, old_state)
        difference = compare_pack(self.packed, native.packed, state.transpose(1, 2), self.part)
        self.stats["decode_checks"] += 1
        self.stats["max_abs_scale_vs_fp64"] = max(self.stats["max_abs_scale_vs_fp64"], difference)
        return out


@torch.inference_mode()
def qualify(wrapper, tok, model, fit, parent):
    identity = identify(parent)
    docs = [d for d in panel() if d["role"] == "holdout"][:2]
    assert len(docs) == 2
    qualifications = {}
    plans = methods("gdn")
    for mask in PLAN["methods"]:
        method = plans[mask]
        for number, doc in enumerate(docs):
            tokens = tok(doc["text"], add_special_tokens=False).input_ids
            prefix, steps = 96, (64, 32)[number]
            assert len(tokens) >= prefix + steps
            audit = {}
            if number == 0:
                audit = dict(prefill_checks=0, decode_checks=0, max_abs_scale_vs_fp64=0.0)
                AuditState.stats = audit
                with patch.object(eager, "LayerState", AuditState):
                    graph.fixed(wrapper, tok, model, fit, method, eager.RequestBank,
                                tokens, prefix, 4, 1, timing=False)
                assert audit["prefill_checks"] == len(model.layers)
                assert audit["decode_checks"] == 4 * len(model.layers)
            eager_rows = graph.fixed(wrapper, tok, model, fit, method, eager.RequestBank,
                                     tokens, prefix, steps, number + 1, timing=False)
            graph_rows = graph.fixed(wrapper, tok, model, fit, method, graph.GraphBank,
                                     tokens, prefix, steps, number + 1, timing=False)
            if eager_rows != graph_rows:
                j = next(j for j, pair in enumerate(zip(eager_rows, graph_rows)) if pair[0] != pair[1])
                save_json(OUT / "qualification/difference.json",
                          dict(mask=mask, document=doc["id"], step=j, eager=eager_rows[j], graph=graph_rows[j]))
                raise ValueError(f"Candidate eager/graph mismatch in {mask}, {doc['id']}, step {j}")
            qualifications[mask + "/" + doc["id"]] = dict(
                mask=mask, steps=steps, prefix=prefix, ids_sha256=ints_sha(tokens[:prefix + steps]),
                positions=graph_rows, physical_writeback_audit=audit, exact_match=True)
    positions = OUT / "qualification/positions.json"
    save_json(positions, qualifications)
    save_json(OUT / "qualification/passed.json", dict(**identity, positions_sha256=digest(positions),
              gpu_name=parent["device"], layers=len(model.layers), cases=len(qualifications)))


def produce_supplement(kind, mode, jobs, parent, producer, output_base=None):
    assert kind == "gdn" and mode == "formal" and output_base == OUT
    identity = identify(parent)
    cert_file = OUT / "qualification/passed.json"
    cert = read(cert_file)
    assert all(cert[k] == v for k, v in identity.items())
    assert cert["positions_sha256"] == digest(OUT / "qualification/positions.json")
    protocol = SLOT / "run/gdn/endpoint_protocol.json"
    assert digest(protocol) == PLAN["parent_protocol"]
    if not (OUT / "endpoint_protocol.json").exists():
        (OUT / "endpoint_protocol.json").write_bytes(protocol.read_bytes())
    rows = []
    mask_for_label = {}
    for row, mask, seed in jobs:
        candidates = [r for r in PLAN["rows"] if (r["question"], r["seed"], r["mask"]) == (row["id"], seed, mask)]
        assert len(candidates) == 1 and candidates[0]["slot"] == os.environ["GDN_SUPPLEMENT_SLOT"]
        record = candidates[0]
        if record["stage"] == "followup":
            gate = read(OUT / "pilot-gate.json")
            assert gate["plan_sha256"] == identity["schedule_sha256"] and len(gate["passed"]) == 2
        method = record["method"]
        mask_for_label[method] = mask
        rows.append((row, method, seed))
    runtime = dict(parent)
    runtime.update(supplemental_identity=identity, qualification_sha256=digest(cert_file),
                   state_writeback=PLAN["scientific_change"], cohort=PLAN["cohort"])
    runtime["backend_id"] = content_sha({"parent": parent["backend_id"], "derived": identity,
                                         "qualification": runtime["qualification_sha256"]})

    def generate(row, label, seed, cap, unit):
        return producer(row, mask_for_label[label], seed, cap, unit)

    generate_verified(kind, mode, rows, runtime, generate, output_base=OUT)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("qualify", "generate"))
    cli.add_argument("--question", type=int)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--mask", choices=tuple(PLAN["methods"]))
    args = cli.parse_args()
    with patch.object(eager, "LayerState", ls_codec.LayerState):
        if args.action == "qualify":
            with patch.object(graph, "qualify", qualify):
                entry.main("qualify")
        else:
            assert args.question and args.seed and args.mask
            with patch.object(entry, "generate_verified", produce_supplement), \
                 patch.object(graph, "output_base", lambda action, protocol: OUT):
                entry.main("formal", [args.mask], [args.question], [args.seed])


if __name__ == "__main__":
    main()
