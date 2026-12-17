"""Grouped draft-extend wrapper for independently captured verification widths."""

from dataclasses import replace
from functools import wraps


def install(captured):
    import torch
    from sglang.kernels.ops.attention import verify_mla
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner,
    )

    base_init = TritonAttnBackend.__init__
    base_forward = TritonAttnBackend.forward_extend
    base_key = EAGLEDraftExtendCudaGraphRunner._make_graph_key

    class FP32Split(verify_mla.VerifyMLA):
        def _alloc(self, size):
            super()._alloc(size)
            self.att_out = torch.empty_like(self.att_out, dtype=torch.float32)

        def _num_splits(self, bs):
            assert self.att_out.dtype==torch.float32
            return 32

    @wraps(base_init)
    def initialize(self, model_runner, skip_prefill=False, kv_indptr_buf=None):
        base_init(self, model_runner, skip_prefill, kv_indptr_buf)
        if not model_runner.is_draft_worker or skip_prefill:
            return
        self.paired_extend_layer = None
        native = self.extend_attention_fwd
        splitter = None
        captured_width = get_spec().speculative_num_draft_tokens

        def dispatch(q, k, v, out, keys, values, qo, kv, indices, mask, causal, mp, width,
                     k_scale, v_scale, scale, **options):
            nonlocal splitter
            if self.paired_extend_layer is None:
                return native(q, k, v, out, keys, values, qo, kv, indices, mask, causal, mp, width,
                              k_scale, v_scale, scale, **options)
            hq, hkv, dim = q.shape[1], k.shape[1], q.shape[2]
            assert width == captured_width and qo.numel() == kv.numel() == 2
            assert q.shape[0] == k.shape[0] == v.shape[0] == width and dim == v.shape[2]
            assert self.dcp_size == self.topk == self.page_size == 1 and not self.enable_deterministic
            assert causal and mask is None and k_scale == v_scale == 1.0
            assert options["page_size"] == 1 and options["sliding_window_size"] == -1
            assert all(options.get(key) is None for key in ("sinks", "score_mod", "aux_tensors", "window_kv_offsets"))
            assert all(x.dtype == torch.bfloat16 for x in (q, k, v, keys, values, out))
            assert verify_mla.can_handle(q, k, v, keys, values, qo, kv, indices, mask, causal, mp, width,
                                         logit_cap=options["logit_cap"],
                                         xai_temperature_len=options["xai_temperature_len"])
            if splitter is None:
                heads, tokens, warps = verify_mla.block_config(dim)
                splitter = FP32Split(1, hq, dim, dim, width, device=q.device, block_h=heads, block_n=tokens,
                                     num_warps=warps, kv_group_num=hq // hkv)
            if torch.cuda.is_current_stream_capturing():
                captured[width] = dict(qo=qo, kv=kv, indices=indices, layer=self.paired_extend_layer)
            return splitter(q, k, v, keys, values, qo, kv, indices, scale, o_out=out, is_causal=True)

        self.extend_attention_fwd = dispatch

    @wraps(base_forward)
    def forward(self, q, k, v, layer, batch, *args, **kwargs):
        if not getattr(self, "is_draft_runner", False) or not batch.forward_mode.is_draft_extend_v2():
            return base_forward(self, q, k, v, layer, batch, *args, **kwargs)
        self.paired_extend_layer = layer.layer_id
        try:
            return base_forward(self, q, k, v, layer, batch, *args, **kwargs)
        finally:
            self.paired_extend_layer = None

    @wraps(base_key)
    def graph_key(self, *args, **kwargs):
        return replace(base_key(self, *args, **kwargs), variant_label="grouped")

    TritonAttnBackend.__init__ = initialize
    TritonAttnBackend.forward_extend = forward
    EAGLEDraftExtendCudaGraphRunner._make_graph_key = graph_key
