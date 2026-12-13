"""Trace Graph intermediates and evaluate both attention kernels on live KV."""

from collections import defaultdict
from functools import wraps
from hashlib import sha256
import os
from types import SimpleNamespace

import torch

from attention import LAYERS, SPLITS


def digest(tensor):
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return sha256(memoryview(raw)).hexdigest()


def install_captures():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer, Qwen3_5LinearDecoderLayer

    seen = SimpleNamespace(layers=defaultdict(dict), attention=defaultdict(dict))
    initialize = TritonAttnBackend.__init__

    @wraps(initialize)
    def init(self, runner, *args, **kwargs):
        initialize(self, runner, *args, **kwargs)
        if not hasattr(self, "replay_verify_seen"):
            return
        method = "verify_shared_kv_fwd" if self.use_verify_shared_kv else "extend_attention_fwd"
        native = getattr(self, method)

        @wraps(native)
        def capture(*values, **options):
            result = native(*values, **options)
            layer = self.replay_verify_layer
            if layer in LAYERS and torch.cuda.is_current_stream_capturing():
                bs = values[6].numel() - 1
                seen.attention[bs][layer] = dict(
                    q=values[0].clone(), k=values[1].clone(), v=values[2].clone(), o=values[3].clone(),
                    metadata=values[4:], options=options,
                )
            return result

        setattr(self, method, capture)

    TritonAttnBackend.__init__ = init

    def wrap_layer(cls):
        native = cls.forward

        @wraps(native)
        def capture(self, *args, **kwargs):
            batch = kwargs.get("forward_batch", args[3] if len(args) > 3 else None)
            observe = (batch is not None and batch.forward_mode.is_target_verify()
                       and torch.cuda.is_current_stream_capturing())
            if observe:
                hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]
                residual = kwargs["residual"] if "residual" in kwargs else args[2]
                assert torch.is_tensor(hidden) and hidden.shape[0] in (4, 8)
                row = dict(input=hidden.clone(), input_residual=None if residual is None else residual.clone())
            result = native(self, *args, **kwargs)
            if observe:
                hidden, residual = result
                row.update(output=hidden.clone(), output_residual=None if residual is None else residual.clone())
                seen.layers[hidden.shape[0] // 4][self.layer_id] = row
            return result

        cls.forward = capture

    wrap_layer(Qwen3_5LinearDecoderLayer)
    wrap_layer(Qwen3_5AttentionDecoderLayer)
    return seen


def replay_state(pool, slots):
    cache = pool.mamba_cache
    assert cache.temporal.dtype == torch.float32 and cache.temporal.shape[0] == 24
    assert cache.intermediate_ssm is None and pool.linear_replayssm_cache_len == 16
    rows = []
    names = ("rawk", "rawv", "k", "d", "g", "beta")
    for slot in slots:
        wp, base, flush = (int(getattr(pool, f"replayssm_{name}")[slot])
                           for name in ("write_pos", "cache_base", "is_flush"))
        ring = torch.arange(base, base + wp, device=cache.temporal.device) % 16
        frozen = {name: getattr(cache, f"replayssm_{name}")[:, slot]
                  .index_select(-1 if name in ("g", "beta") else -2, ring).cpu() for name in names}
        checkpoint = cache.temporal[:, slot].cpu()
        convolution = [tensor[:, slot].cpu() for tensor in cache.conv]
        rows.append(dict(write_pos=wp, cache_base=base, flush=flush, physical_state_slot=slot, layers=[
            dict(checkpoint=digest(checkpoint[layer]), conv=[digest(x[layer]) for x in convolution],
                 valid_ring={k: digest(v[layer]) for k, v in frozen.items()}) for layer in range(24)
        ]))
    return rows


def run_both(snapshot, batch, backend):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.verify_mla import VerifyMLA, block_config

    class AuditSplit(VerifyMLA):
        def _alloc(self, max_bs):
            super()._alloc(max_bs)
            self.att_out = torch.empty_like(self.att_out, dtype=torch.float32)

        def _num_splits(self, bs):
            return SPLITS

    q, k, v, executed = (snapshot[name] for name in ("q", "k", "v", "o"))
    keys, values, qo, kv, indices, mask, causal, mp, width, ks, vs, scale = snapshot["metadata"]
    options = {name: value for name, value in snapshot["options"].items() if name != "max_bs"}
    assert causal and width == 4 and ks == vs == 1 and backend.page_size == 1
    assert qo.shape[0] == batch + 1 and q.shape == (batch * 4, 16, 256)
    assert options["logit_cap"] == 0 and options["sliding_window_size"] == -1
    assert options["sinks"] is None and options.get("score_mod") is None and options.get("aux_tensors") is None
    options["page_size"] = backend.page_size
    extend = torch.empty_like(executed)
    extend_attention_fwd(q, k, v, extend, keys, values, qo, kv, indices, mask, causal, mp,
                         width, ks, vs, scale, **options)
    heads, tokens, warps = block_config(256)
    split = AuditSplit(batch, 16, 256, 256, 4, device=q.device, block_h=heads,
                       block_n=tokens, num_warps=warps, kv_group_num=4)
    grouped = split(q, k, v, keys, values, qo, kv, indices, scale, is_causal=True)
    replayed = extend if os.environ["GDN_VERIFY_ROUTE"] == "extend" else grouped
    return extend, grouped, split, torch.equal(executed, replayed)


def error(value, reference):
    diff = value.double() - reference.double()
    return dict(relative_l2=float(diff.norm() / reference.double().norm().clamp_min(1e-12)),
                max_abs=float(diff.abs().max()), different=int(diff.count_nonzero()))


def dense_reference(snapshot, split, extend, grouped, prefix, req, pos):
    q, k, v = (snapshot[name] for name in ("q", "k", "v"))
    keys, values, *rest = snapshot["metadata"]
    scale = rest[-1]
    row = req * 4 + pos
    # Pick the strongest discrepancy in the relevant query, plus a fixed head.
    gaps = (extend[row].float() - grouped[row].float()).square().sum(-1)
    heads = sorted({0, int(gaps.argmax())})
    active = max(1, min(SPLITS, prefix.numel() // split.block_n))
    stride = prefix.numel() // active
    spans = [(i * stride, prefix.numel() if i + 1 == active else (i + 1) * stride)
             for i in range(active)]
    assert [x for a, b in spans for x in range(a, b)] == list(range(prefix.numel()))
    result = []
    for head in heads:
        kv_head = head // 4
        query = q[row, head].cpu().double()
        start = req * 4
        prefix_k = keys[:, kv_head].index_select(0, prefix).cpu().double()
        prefix_v = values[:, kv_head].index_select(0, prefix).cpu().double()
        suffix_k = k[start:start + pos + 1, kv_head].cpu().double()
        suffix_v = v[start:start + pos + 1, kv_head].cpu().double()
        scores = prefix_k.mv(query) * scale
        suffix_scores = suffix_k.mv(query) * scale
        all_scores = torch.cat((scores, suffix_scores))
        all_values = torch.cat((prefix_v, suffix_v))
        dense = torch.softmax(all_scores, dim=0) @ all_values
        part = split.att_out[req, head, :active, pos].cpu().double()
        lse = split.att_lse[req, head, :active, pos].cpu().double()
        lse_reference = torch.stack([scores[a:b].logsumexp(0) for a, b in spans])
        part_reference = torch.stack([torch.softmax(scores[a:b], dim=0) @ prefix_v[a:b] for a, b in spans])
        merge = torch.softmax(torch.cat((lse, suffix_scores)), dim=0) @ torch.cat((part, suffix_v))
        old, new = extend[row, head].cpu(), grouped[row, head].cpu()
        result.append(dict(
            request=req, query_index=pos, head=head, kv_head=kv_head, splits=spans,
            split_intermediate_dtype=str(split.att_out.dtype), split_lse_dtype=str(split.att_lse.dtype),
            extend_vs_fp64=error(old, dense), grouped_vs_fp64=error(new, dense),
            fp32_partials_vs_fp64=error(part, part_reference),
            max_split_lse_abs=float((lse - lse_reference).abs().max()),
            fp64_remerge_vs_fp64_dense=error(merge, dense),
            kernel_vs_rounded_fp64_remerge=error(new, merge.to(new.dtype)),
        ))
    return result


def record_attention(captures, backend, pool, batch, positions, point, input_name):
    assert set(captures) == set(LAYERS)
    assert not backend.kv_index_translator.is_translating
    size = len(positions)
    locations = batch.out_cache_loc.view(size, 4)
    requests = batch.req_pool_indices[:size].tolist()
    result = {}
    for layer, snapshot in sorted(captures.items()):
        keys, values, qo, kv, indices, mask, causal, mp, width, ks, vs, scale = snapshot["metadata"]
        assert kv[:size + 1].tolist() == backend.kv_indptr[:size + 1].tolist()
        assert qo.tolist() == list(range(0, 4 * (size + 1), 4))
        limits = kv.tolist()
        mask_limits = mp.tolist() if mask is not None else None
        assert causal and width == 4 and ks == vs == 1
        row = dict(q=snapshot["q"].cpu(), k=snapshot["k"].cpu(), v=snapshot["v"].cpu(),
                   out=snapshot["o"].cpu(), scale=scale, prefix=[], explicit_mask=mask is not None)
        prefix_by_request = []
        for req, req_slot in enumerate(requests):
            lo, hi = limits[req:req + 2]
            prefix = indices[lo:hi].long()
            assert hi - lo == positions[req][0]
            assert torch.equal(prefix, pool.req_to_token[req_slot, :hi - lo])
            suffix = locations[req].long()
            assert torch.equal(suffix, pool.req_to_token[req_slot, hi - lo:hi - lo + 4])
            assert not torch.isin(suffix, prefix).any()
            assert torch.equal(keys[suffix], snapshot["k"][4 * req:4 * req + 4])
            assert torch.equal(values[suffix], snapshot["v"][4 * req:4 * req + 4])
            if mask is not None:
                begin, end = mask_limits[req:req + 2]
                matrix = mask[begin:end].view(4, hi - lo + 4).bool()
                assert matrix[:, :hi - lo].all()
                assert torch.equal(matrix[:, hi - lo:], torch.ones_like(matrix[:, hi - lo:]).tril())
            item = dict(history=hi - lo, history_index_sha256=digest(prefix), suffix_slots=suffix.tolist())
            # Read only a few layers' complete KV values. Physical index, suffix
            # and mask validation above covers every full-attention layer.
            if layer in (3, 7, 31) and point in ("first", "fork"):
                for name, cache in (("keys", keys), ("values", values)):
                    h = sha256()
                    for chunk in prefix.split(4096):
                        raw = cache.index_select(0, chunk).cpu().contiguous().view(torch.uint8).numpy()
                        h.update(memoryview(raw))
                    item[name + "_sha256"] = h.hexdigest()
            row["prefix"].append(item)
            prefix_by_request.append(prefix)
        if layer == 3 and point in ("first", "fork"):
            extend, grouped, split, same = run_both(snapshot, size, backend)
            row["bitwise_reproduces_live_branch"] = bool(same)
            row["same_inputs"] = error(grouped.cpu(), extend.cpu())
            candidate = {"speed32": 3, "aime30": 1}[input_name] if point == "fork" else 0
            row["high_precision_heads"] = dense_reference(snapshot, split, extend, grouped,
                                                         prefix_by_request[0], 0, candidate)
        result[layer] = row
    return result
