"""Replay one failed request. All output here is diagnostic, including an EOS."""
from array import array
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
from unittest.mock import patch

out = Path(__file__).resolve().parent
root = out.parents[4]
os.chdir(root)
sys.path.insert(0, str(root))
import torch
import gdn_sglang as runner
from endpoint_protocol import ints_sha
from study import read, save_json


def tensor_stats(tensor):
    t = tensor.detach()
    finite = torch.isfinite(t)
    bad = t.numel() - int(finite.sum().item())
    stats = {"dtype": str(t.dtype), "shape": list(t.shape), "nonfinite": bad,
             "max_finite_abs": float(torch.where(finite, t.abs(), 0.).max().item())}
    if bad:
        stats.update(nan=int(t.isnan().sum().item()), posinf=int(t.isposinf().sum().item()),
                     neginf=int(t.isneginf().sum().item()),
                     first_bad_index=(~finite).nonzero()[0].tolist())
    return stats


def main():
    incident = read(out.parent / "incident.json")
    position = incident["tokens_before_invalid_logits"]
    label, sample, seed = incident["method"], incident["question"], incident["seed"]
    original_hook = runner.RequestBank.hook
    rows = []

    def watch(bank, name, native, dispatcher, kw):
        layer = bank.layer
        step = bank.reads[layer] + 1
        if name != "packed_decode" or abs(step - position) > 2:
            return original_hook(bank, name, native, dispatcher, kw)
        packed = bank.codecs[layer].packed
        before = {s: tensor_stats(kw[s]) for s in ("mixed_qkv", "a", "b")}
        before.update(fp16=tensor_stats(packed.high), scale=tensor_stats(packed.scale))
        value = original_hook(bank, name, native, dispatcher, kw)
        rows.append(dict(generated_tokens=step, layer=layer, before=before,
                         output=tensor_stats(value), fp16_after=tensor_stats(packed.high),
                         scale_after=tensor_stats(packed.scale)))
        return value

    def replay(kind, mode, jobs, runtime, producer, output_base=None):
        (row, method, actual_seed), = jobs
        assert (kind, mode, row["id"], method, actual_seed) == ("gdn", "formal", sample, label, seed)
        assert runtime["backend_id"] == incident["backend_id"]
        assert runtime["protocol_sha256"] == incident["protocol_sha256"]
        report = dict(scope="diagnostic", formal_credit=False, question=sample, method=label, seed=seed,
                      backend_id=runtime["backend_id"], protocol_sha256=runtime["protocol_sha256"],
                      cap=row["cap"], start_utc=datetime.now(timezone.utc).isoformat())
        save_json(out / "start.json", report)
        try:
            result = producer(row, label, seed, row["cap"], out)
        except FloatingPointError as error:
            tb = error.__traceback__
            while tb and tb.tb_frame.f_code is not producer.__code__:
                tb = tb.tb_next
            if tb is None:
                raise
            frame = tb.tb_frame.f_locals
            ids = frame["tokens"]
            if error.args != ((label, len(ids)),):
                raise
            report.update(status="nonfinite_logits", logits=tensor_stats(frame["logits"]))
            bank = frame["bank"]
            report["packed_at_failure"] = {
                i: dict(fp16=tensor_stats(codec.packed.high), scale=tensor_stats(codec.packed.scale))
                for i, codec in bank.codecs.items()}
        else:
            ids = result["output_ids"]
            report.update(status="completed_in_replay", end=result["end"])
        save_json(out / "layer_observations.json", rows)
        prefix = array("q", ids)
        if sys.byteorder != "little":
            prefix.byteswap()
        tmp = out / "generated_ids.tmp"
        tmp.write_bytes(prefix.tobytes())
        tmp.replace(out / "generated_ids.int64le")
        report.update(count=len(ids), token_sha256_int64le=ints_sha(ids), observed_layer_steps=len(rows),
                      finish_utc=datetime.now(timezone.utc).isoformat())
        save_json(out / "outcome.json", report)

    with patch.object(runner, "generate_verified", replay), patch.object(runner.RequestBank, "hook", watch):
        runner.main("formal", [label], [int(sample.rsplit("_", 1)[1])], [seed])


if __name__ == "__main__":
    main()
