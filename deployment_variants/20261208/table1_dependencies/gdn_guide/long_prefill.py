"""Preserve the target's FP32 prefill state until the final prompt chunk."""

def install(span):
    import torch
    import target
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    original = GDNAttnBackend.forward_extend
    active = None

    def track(backend, layer, forward_batch, *args, **kwargs):
        nonlocal active
        if forward_batch.forward_mode.is_target_verify():
            return original(backend, layer, forward_batch, *args, **kwargs)
        previous, active = active, span(forward_batch)
        try:
            return original(backend, layer, forward_batch, *args, **kwargs)
        finally:
            active = previous

    class ChunkedLeap(target.LeapLayer):
        def prefill(self, fn, dispatcher, kw):
            assert active is not None
            prefix, count, total = active
            if prefix == 0 and count == total:
                return super().prefill(fn, dispatcher, kw)
            assert prefix + count <= total
            assert kw["cache_indices"].numel() == 1 and not kw.get("return_intermediate_states", False)
            if prefix == 0:
                self.prefill_state = torch.zeros((1, self.heads, 128, 128), device="cuda", dtype=torch.float32)
                self.prefill_count = 0
            assert self.prefill_count == prefix
            state = self.prefill_state
            output = fn(dispatcher, **dict(kw, ssm_states=state,
                                          cache_indices=torch.zeros_like(kw["cache_indices"])))
            self.prefill_count += count
            if self.prefill_count == total:
                self.codec.window.reset()
                self.codec.write(state[0])
                self.prefill_state = None
            return output

    GDNAttnBackend.forward_extend = track
    target.LeapLayer = ChunkedLeap
