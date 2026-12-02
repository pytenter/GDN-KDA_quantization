"""Isolated diagnostic replay on the frozen SGLang runner, with passive trace capture."""
from datetime import datetime, timezone
from copy import copy
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import gdn_sglang as runner
from endpoint_protocol import ints_sha
from gdn_fast_state import LayerState
from study import digest, read, save_json


def utc():
    return datetime.now(timezone.utc).isoformat()


def host(tensor):
    return tensor.detach().to("cpu", copy=True)


def fp(tensor):
    return host(tensor).float().numpy()


def same_bits(left, right):
    kind = {1:torch.int8, 2:torch.int16, 4:torch.int32}[left.element_size()]
    return left.dtype == right.dtype and torch.equal(left.view(kind), right.view(kind))


def save_npz(file, **values):
    if file.exists():
        raise FileExistsError(file)
    tmp = file.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        np.savez(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(file)


def signed_hadamard():
    signs = np.fromiter((1 - 2 * (int(i).bit_count() % 2) for i in range(128)), dtype=np.float32)
    ids = np.arange(128)
    transform = signs[ids[:, None] & ids[None, :]] / np.float32(np.sqrt(128))
    assert np.allclose(transform.T @ transform, np.eye(128), rtol=0., atol=1e-6)
    return torch.from_numpy(transform).cuda()


class Drives:
    """Keep only one layer's input drives on the host; persist only the affected head/column."""
    def __init__(self, count):
        self.capacity = count + 1
        self.chunk = 512
        self.n = self.flushed = 0
        self.gpu = {}
        self.cpu = {}

    def add(self, step, kw):
        if step > self.capacity:
            return
        assert step == self.n + 1
        for key in ("mixed_qkv", "a", "b"):
            row = kw[key].detach().reshape(-1)
            if key not in self.gpu:
                self.gpu[key] = row.new_empty((self.chunk, row.numel()))
                self.cpu[key] = torch.empty(self.capacity, row.numel(), dtype=row.dtype)
            self.gpu[key][self.n % self.chunk].copy_(row)
        self.n = step
        if step % self.chunk == 0:
            self.flush()

    @torch.inference_mode()
    def flush(self):
        length = self.n - self.flushed
        if length:
            for key in self.gpu:
                start = self.flushed % self.chunk
                self.cpu[key][self.flushed:self.n].copy_(self.gpu[key][start:start+length])
            self.flushed = self.n

    def column(self, head, col, heads, first=0):
        self.flush()
        part = slice(first, self.n)
        qkv = self.cpu["mixed_qkv"][part].reshape(self.n-first, -1, 128)
        nk, rem = divmod(qkv.shape[1] - heads, 2)
        assert rem == 0 and heads % nk == 0
        qh = head // (heads // nk)
        return dict(q=qkv[:, qh].float().numpy(), k=qkv[:, nk+qh].float().numpy(),
                    value=qkv[:, 2*nk+head, col].float().numpy(),
                    a=self.cpu["a"][part, head].float().numpy(),
                    b=self.cpu["b"][part, head].float().numpy(),
                    b_dtype=str(self.cpu["b"].dtype))


class Trace:
    layer = 24
    watched_head = 25
    watched_col = 6

    def __init__(self, out, incident, label):
        self.out = out
        self.label = label
        self.expected = incident["tokens"]
        self.histories = {self.layer: Drives(self.expected)}
        self.initial = {}
        self.series = {}
        self.window = []
        self.fault = None
        self.original_hook = runner.RequestBank.hook
        self.original_prefill = LayerState.prefill

    def save_column_state(self, step, packed, output=None):
        capacity = self.expected + 1
        if step > capacity:
            return
        h, v = self.watched_head, self.watched_col
        fields = dict(high=packed.high[h, :, v], codes=packed.codes[h, :, v],
                      scale=packed.scale[h, 0, v])
        if output is not None:
            fields["out"] = output.flatten()[h*128+v]
        for name, val in fields.items():
            if name not in self.series:
                self.series[name] = val.new_zeros((capacity + 1,) + tuple(val.shape))
            self.series[name][step].copy_(val)

    def hook(self, bank, name, native, dispatcher, kw):
        layer = bank.layer
        if name == "extend":
            def prefill(state, native_vk):
                original = host(native_vk[0])
                self.original_prefill(state, native_vk)
                p = state.packed
                self.initial[layer] = (original, host(p.high), host(p.codes), host(p.scale))
                if layer == self.layer:
                    self.save_column_state(0, p)
            with patch.object(LayerState, "prefill", prefill):
                return self.original_hook(bank, name, native, dispatcher, kw)
        assert name == "packed_decode"
        step = bank.reads[layer] + 1
        state = bank.codecs[layer]
        if layer == self.layer or "random" in self.label:
            if layer not in self.histories:
                self.histories[layer] = Drives(self.expected)
            self.histories[layer].add(step, kw)
        observe = abs(step - self.expected) <= 3
        near = observe and self.fault is None
        if observe:
            before = dict(inputs_finite=all(bool(torch.isfinite(kw[n]).all()) for n in ("mixed_qkv","a","b")),
                          old_high_finite=bool(torch.isfinite(state.packed.high).all()),
                          old_scale_finite=bool(torch.isfinite(state.packed.scale).all()))
        control = layer == self.layer and step in (1, 16384, 32768)
        if near or control:
            packed = state.packed
            old = tuple(t.clone() for t in (packed.high, packed.codes, packed.scale))
        out = self.original_hook(bank, name, native, dispatcher, kw)
        if observe:
            self.window.append(dict(step=step,layer=layer,**before,
                                    new_high_nonfinite=int((~torch.isfinite(state.packed.high)).sum()),
                                    new_scale_nonfinite=int((~torch.isfinite(state.packed.scale)).sum()),
                                    output_nonfinite=int((~torch.isfinite(out)).sum())))
        if layer == self.layer:
            self.save_column_state(step, state.packed, out)
            if "random" not in self.label and step % 8192 == 0:
                first = step - 8192
                fields = self.histories[layer].column(self.watched_head,self.watched_col,32,first)
                for key,tensor in self.series.items():
                    copy_cpu = host(tensor[first:step+1])
                    fields["actual_"+key] = (copy_cpu.float() if key in ("scale","out") else copy_cpu).numpy()
                saved = self.out/"chunks"
                saved.mkdir(exist_ok=True)
                save_npz(saved/("%05d_to_%05d.npz" % (first+1,step)),**fields)
        if control:
            sample = self.out / ("control_%05d" % step)
            sample.mkdir()
            self.capture_step(layer, step, self.watched_head, 3, self.watched_col, state, old, kw,
                              out, native, dispatcher, sample)
        if near:
            bad = (~torch.isfinite(packed.high)).nonzero()
            if bad.numel():
                h, slot, v = [int(x) for x in bad[0].tolist()]
                self.fault = self.capture_step(layer, step, h, slot, v, state, old, kw, out,
                                               native, dispatcher, self.out)
                self.finish()
        return out

    def capture_step(self, layer, step, h, slot, v, state, old, kw, core, native, dispatcher, folder):
        hi, codes, scale = old
        kept = state.part.high
        low = state.part.low
        krow = int(kept[h, slot])
        nk = (kw["mixed_qkv"].numel() // 128 - state.heads) // 2
        qh = h // (state.heads // nk)
        qkv = kw["mixed_qkv"].reshape(-1, 128)
        initial, initial_high, initial_codes, initial_scale = self.initial[layer]
        # The upstream operator expects unrotated dense [V,K]. Assemble it
        # independently, then change basis on each side of the native update.
        hmat = signed_hadamard()
        assert torch.allclose(hmat, state.hadamard, rtol=0., atol=1e-8)
        logical = torch.empty((state.heads,128,128), device="cuda", dtype=torch.float32)
        logical.scatter_(1, kept[..., None].expand_as(hi), hi.float())
        logical.scatter_(1, low[..., None].expand_as(codes), codes.float() * scale)
        physical = (hmat @ logical).transpose(-1,-2).unsqueeze(0).contiguous()
        native_kw = dict(kw, ssm_states=physical, cache_indices=torch.zeros_like(kw["cache_indices"]))
        native_out = native(dispatcher, **native_kw)
        upstream = (hmat.T @ physical[0, h, v].float()).contiguous()
        fit = torch.load(ROOT/"run/gdn/fit"/f"layer_{layer:02}.pt", map_location="cpu", weights_only=True)["H_row_c"]
        order = fit["random"][11939] if "random" in self.label else fit["order"]
        kept_cpu = host(kept)
        assert torch.equal(order[:, :16].sort(1).values, kept_cpu)
        comp = np.setdiff1d(np.arange(128), kept_cpu[h].numpy())
        assert np.array_equal(comp, host(low[h]).numpy())
        b = state.packed
        mirror = copy(state)
        mirror.packed = type(b)(high=hi.clone(), codes=codes.clone(), scale=scale.clone())
        mirror_out, mirror_state = mirror.decode(kw["mixed_qkv"], kw["a"], kw["b"], kw["A_log"],
                                                 kw["dt_bias"], trace=True)
        same = all(same_bits(left, right)
                   for left,right in ((b.high[h,:,v],mirror.packed.high[h,:,v]), (b.codes[h,:,v],mirror.packed.codes[h,:,v]),
                                      (b.scale[h,:,v],mirror.packed.scale[h,:,v]),
                                      (core.reshape(-1)[h*128+v:h*128+v+1],mirror_out.reshape(-1)[h*128+v:h*128+v+1])))
        upstream_value = float(upstream[krow].item())
        record = dict(layer=layer, head=h, slot=slot, logical_k=krow, v=v, step=step,
                          output_dtype=str(core.dtype), qkv_dtype=str(kw["mixed_qkv"].dtype),
                          finite_input=all(bool(torch.isfinite(kw[n]).all()) for n in ("mixed_qkv","a","b","A_log","dt_bias")),
                          finite_old=bool(torch.isfinite(hi).all() and torch.isfinite(scale).all()),
                          upstream_value=upstream_value if np.isfinite(upstream_value) else str(upstream_value),
                          fused_saved=str(float(b.high[h,slot,v].item())),
                          frozen_mask_matches=True, fused_trace_same_write_and_readout_bits=same)
        save_npz(folder/"fault_step.npz", high_idx=kept_cpu[h].numpy(), low_idx=comp,
                 old_high=host(hi[h,:,v]).numpy(), old_codes=host(codes[h,:,v]).numpy(), old_scale=fp(scale[h,0,v]),
                 saved_high=host(b.high[h,:,v]).numpy(), saved_codes=host(b.codes[h,:,v]).numpy(), saved_scale=fp(b.scale[h,0,v]),
                 q=fp(qkv[qh]), k=fp(qkv[nk+qh]), value=fp(qkv[2*nk+h,v]),
                 a=fp(kw["a"].flatten()[h]), b=fp(kw["b"].flatten()[h]), log_a=fp(kw["A_log"].flatten()[h]),
                 bias=fp(kw["dt_bias"].flatten()[h]), b_dtype=str(kw["b"].dtype),
                 upstream_updated=fp(upstream), fused_precast=fp(mirror_state[h,v]),
                 upstream_out=fp(native_out.reshape(state.heads,128)[h,v]),
                 fused_out=fp(core.reshape(state.heads,128)[h,v]),
                 initial_native=initial[h,v].float().numpy(), initial_high=initial_high[h,:,v].numpy(),
                 initial_codes=initial_codes[h,:,v].numpy(), initial_scale=initial_scale[h,0,v].float().numpy())
        save_json(folder/("first_bad_write.json" if folder == self.out else "finite_control.json"), record)
        return record

    @torch.inference_mode()
    def finish(self):
        target = self.out/"real_column_history.npz"
        if target.exists():
            return
        if self.fault and self.fault["layer"] in self.histories:
            h,v = self.fault["head"],self.fault["v"]
            layer = self.fault["layer"]
            drives = self.histories[layer]
            fields = drives.column(h,v,32)
            if (layer,h,v) == (self.layer,self.watched_head,self.watched_col):
                for key,tensor in self.series.items():
                    t = host(tensor[:drives.n+1])
                    fields["actual_"+key] = (t.float() if key in ("scale","out") else t).numpy()
            save_npz(target, **fields)


def main(case):
    cases = {"selected":"H_row_c_16", "random":"H_row_c_random11939"}
    label = cases[case]
    incident = read(BASE/"continuation_20261129/failures"/("aime26_10_s1_"+label+".json"))
    out = HERE/case
    out.mkdir(exist_ok=False)
    trace = Trace(out, incident, label)

    def run(kind, mode, jobs, runtime, producer, output_base=None):
        (row, method, seed), = jobs
        assert (kind,mode,row["id"],method,seed) == ("gdn","formal","aime26_10",label,1)
        assert (runtime["backend_id"],runtime["protocol_sha256"]) == (incident["backend"],incident["protocol"])
        import sglang
        library = Path(sglang.__file__).resolve().parent
        native_files = ("kernels/ops/attention/fla/fused_recurrent.py", "kernels/ops/attention/fla/op.py",
                        "srt/layers/attention/linear/kernels/gdn_triton.py","srt/layers/attention/linear/gdn_backend.py")
        result = dict(case=case, method=label, scope="diagnostic", formal_credit=False, start_utc=utc(),
                      backend_id=runtime["backend_id"], protocol_sha256=runtime["protocol_sha256"],
                      sglang=runtime["sglang"], torch=runtime["torch"], gpu=runtime["gpu"],
                      native_sha256={p:digest(library/p) for p in native_files},
                      fla_fast_ops_environment=os.getenv("FLA_USE_FAST_OPS"),
                      formal_observed_count=incident["tokens"], formal_start_sha256=incident["start_sha256"])
        save_json(out/"start.json", result)
        try:
            if case == "selected":
                previous = BASE/"incidents/20261129_q10_s1_H_row_c_16/diagnostic"
                file = previous/"generated_ids.int64le"
                expected_hash = read(previous/"outcome.json")["token_sha256_int64le"]
                assert digest(file) == expected_hash
                ids = np.fromfile(file, dtype="<i8")
                assert len(ids) == incident["tokens"]
                ctx = inspect.getclosurevars(producer).nonlocals
                with torch.inference_mode(), runner.RequestBank(ctx["model"],ctx["plans"][label],ctx["fit"]) as bank:
                    batch = runner.Batch(ctx["wrapper"],ctx["tok"],row["ids"],row["cap"])
                    logits = batch.extend(row["ids"])
                    assert torch.isfinite(logits).all()
                    forced = torch.as_tensor(ids, device="cuda", dtype=torch.long)
                    failure = None
                    for t in range(len(ids)):
                        logits = batch.decode(forced[t:t+1],len(row["ids"])+t)
                        if not torch.isfinite(logits).all():
                            failure = t+1
                            break
                        if (t+1)%1024 == 0:
                            save_json(out/"progress.json",{"tokens":t+1,"utc":utc()})
                result.update(input="sha_verified_fixed_tokens", token_sha256=expected_hash, nonfinite_logits_at=failure)
            else:
                try:
                    value = producer(row,label,seed,row["cap"],out)
                except FloatingPointError as exc:
                    tb = exc.__traceback__
                    while tb and tb.tb_frame.f_code is not producer.__code__:
                        tb = tb.tb_next
                    if not tb:raise
                    ids = tb.tb_frame.f_locals["tokens"]
                    if exc.args != ((label,len(ids)),):raise
                    result["nonfinite_logits_at"] = len(ids)
                else:
                    ids = value["output_ids"]
                    result.update(nonfinite_logits_at=None, end=value["end"])
                np.asarray(ids,dtype="<i8").tofile(out/"generated_ids.int64le")
                result.update(input="original_seeded_sampler", token_sha256=ints_sha(ids), full_original_token_stream_available=False)
        finally:
            save_json(out/"near_failure_window.json", trace.window)
            trace.finish()
        result.update(first_bad_write=trace.fault, finish_utc=utc())
        save_json(out/"capture.json",result)

    def hook(bank, name, native, dispatcher, kw):
        return trace.hook(bank, name, native, dispatcher, kw)
    with patch.object(runner.RequestBank,"hook",hook),patch.object(runner,"generate_verified",run):
        runner.main("formal",[label],[10],[1])


if __name__=="__main__":
    main(sys.argv[1])
