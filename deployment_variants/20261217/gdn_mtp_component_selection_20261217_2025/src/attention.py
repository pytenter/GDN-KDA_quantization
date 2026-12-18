"""Select the existing grouped prefix/causal suffix verifier for GDN on SM89."""

from functools import wraps
from hashlib import file_digest
from pathlib import Path


LAYERS = tuple(range(3, 32, 4))
WIDTH = 4
SPLITS = 16
NATIVE_HASHES = {
    "verify_mla.py": "d8616b1648293df806c57e46b1caaecfe31529a01f2e2a78c864cdf1fe7c77ce",
    "triton_backend.py": "16e2572d15597175e136a04eaee7000d08da0b4fbc3380f8badb8f8250646f09",
}


def install(route, output, diagnostic):
    import torch
    from sglang.kernels.ops.attention import verify_mla
    from sglang.srt.layers.attention import triton_backend
    from sglang.srt.managers.scheduler import Scheduler
    from runner import write

    assert route in {"extend", "grouped"}
    for module in (verify_mla, triton_backend):
        path = Path(module.__file__)
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == NATIVE_HASHES[path.name], path

    class FixedSplits(verify_mla.VerifyMLA):
        def _alloc(self, max_bs):
            super()._alloc(max_bs)
            self.att_out = torch.empty_like(self.att_out, dtype=torch.float32)

        def _num_splits(self, bs):
            assert self.att_out.dtype==torch.float32
            return SPLITS

    backend = triton_backend.TritonAttnBackend
    native_init = backend.__init__
    native_extend = backend.forward_extend
    native_state = Scheduler.get_internal_state
    capture_routes = set()

    @wraps(native_init)
    def init(self, model_runner, skip_prefill=False, kv_indptr_buf=None):
        native_init(self, model_runner, skip_prefill, kv_indptr_buf)
        if model_runner.is_draft_worker or skip_prefill:
            return
        assert triton_backend.is_qwen3_5(model_runner.model_config.hf_config)
        assert not self.use_mla and not self.use_verify_splitkv and not self.use_verify_shared_kv
        assert not self.enable_deterministic and self.dcp_size == self.page_size == self.topk == 1
        assert (self.num_head, self.num_kv_head, self.v_head_dim, self.num_draft_tokens) == (16, 4, 256, WIDTH)
        self.replay_verify_layer = None
        self.replay_verify_seen = False
        self.replay_split_counters = (
            torch.zeros((2, len(LAYERS)), dtype=torch.int32, device=self.device) if diagnostic else None
        )
        if route == "extend":
            extend = self.extend_attention_fwd

            def observe_extend(*args, **kwargs):
                result = extend(*args, **kwargs)
                if self.replay_verify_layer is not None:
                    record(self, args[0], args[4], args[6])
                return result

            self.extend_attention_fwd = observe_extend
            return

        self.replay_split_shadow = (
            torch.empty((2, len(LAYERS), 3), dtype=torch.float32, device=self.device) if diagnostic else None
        )
        heads, tokens, warps = verify_mla.block_config(256)
        verifier = FixedSplits(self.req_to_token_pool.size, 16, 256, 256, WIDTH,
                               device=self.device, block_h=heads, block_n=tokens,
                               num_warps=warps, kv_group_num=4)

        def grouped(q, k, v, o, keys, values, qo, kv, indices, mask, causal, mask_indptr,
                    width, k_scale, v_scale, scale, *, logit_cap, sliding_window_size,
                    sinks, window_kv_offsets, xai_temperature_len, max_bs):
            assert self.replay_verify_layer in LAYERS and causal
            assert width == WIDTH and k_scale == v_scale == 1.0 and window_kv_offsets is None
            assert all(t.dtype == torch.bfloat16 and t.stride(-1) == 1
                       for t in (q, k, v, o, keys, values))
            assert verify_mla.can_handle(
                q, k, v, keys, values, qo, kv, indices, mask, causal, mask_indptr, width,
                sliding_window_size=sliding_window_size, sinks=sinks, logit_cap=logit_cap,
                xai_temperature_len=xai_temperature_len,
            ), "unsupported four-position GDN grouped attention"
            verifier(q, k, v, keys, values, qo, kv, indices, scale, o_out=o, is_causal=True)
            if diagnostic:
                # The original backend already wrote KV in this same forward.
                ref = torch.empty_like(o)
                self.extend_attention_fwd(
                    q, k, v, ref, keys, values, qo, kv, indices, mask, causal, mask_indptr, width,
                    k_scale, v_scale, scale, logit_cap=logit_cap,
                    sliding_window_size=sliding_window_size, sinks=sinks,
                    window_kv_offsets=window_kv_offsets, xai_temperature_len=xai_temperature_len,
                    page_size=self.page_size,
                )
                reference = ref.float()
                delta = o.float() - reference
                audit = torch.stack((delta.norm() / reference.norm().clamp_min(1e-12),
                                     delta.abs().amax(), (~torch.isfinite(delta)).sum().float()))
                self.replay_split_shadow[qo.numel() - 2, LAYERS.index(self.replay_verify_layer)].copy_(audit)
            record(self, q, keys, qo)
            return True

        self.use_verify_shared_kv = True
        self.verify_shared_kv_fwd = grouped

    def record(self, query, keys, qo):
        batch = qo.numel() - 1
        layer = self.replay_verify_layer
        assert layer in LAYERS and 1 <= batch <= 2
        assert query.shape == (batch * WIDTH, 16, 256) and keys.shape[1:] == (4, 256)
        self.replay_verify_seen = True
        capture_routes.add((layer, batch, query.shape[0], str(query.dtype), str(keys.dtype)))
        if diagnostic:
            self.replay_split_counters[batch - 1, LAYERS.index(layer)].add_(1)

    @wraps(native_extend)
    def extend(self, q, k, v, layer, forward_batch, *args, **kwargs):
        if not hasattr(self, "replay_verify_seen") or not forward_batch.forward_mode.is_target_verify():
            return native_extend(self, q, k, v, layer, forward_batch, *args, **kwargs)
        self.replay_verify_layer = layer.layer_id
        self.replay_verify_seen = False
        try:
            result = native_extend(self, q, k, v, layer, forward_batch, *args, **kwargs)
            assert self.replay_verify_seen, "target verify did not use its designated attention"
            return result
        finally:
            self.replay_verify_layer = None

    @wraps(native_state)
    def state(self, *args, **kwargs):
        result = native_state(self, *args, **kwargs)
        write(output / "target-path.json", {
            "route": route,
            "split_count": SPLITS if route == "grouped" else None,
            "partial_dtype": "torch.float32" if route == "grouped" else None,
            "native_source_sha256": NATIVE_HASHES,
            "dispatch_shapes": [
                dict(layer=layer, batch=batch, query_rows=rows, query_dtype=q, kv_dtype=kv)
                for layer, batch, rows, q, kv in sorted(capture_routes)
            ],
            "device_replay_counters_in_qualification": diagnostic,
        })
        return result

    backend.__init__ = init
    backend.forward_extend = extend
    Scheduler.get_internal_state = state
