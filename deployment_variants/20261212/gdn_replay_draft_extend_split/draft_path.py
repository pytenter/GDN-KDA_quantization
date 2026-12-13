"""Capture two implementations of the same single-request MTP extension graph."""

from dataclasses import replace
from functools import wraps


ROUTES = ("extend", "grouped")
SPLITS = 32


def install(scope, verify_width=4):
    import torch
    from sglang.kernels.ops.attention import verify_mla
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
        EAGLEDraftExtendCudaGraphRunner,
    )

    base_init = TritonAttnBackend.__init__
    base_forward = TritonAttnBackend.forward_extend
    base_capture = EAGLEDraftExtendCudaGraphRunner.capture_one_shape
    base_key = EAGLEDraftExtendCudaGraphRunner._make_graph_key
    dispatch_shapes = set()
    scope["captured_indices"] = {}

    class FP32Split(verify_mla.VerifyMLA):
        def _alloc(self, size):
            super()._alloc(size)
            self.att_out = torch.empty_like(self.att_out, dtype=torch.float32)

        def _num_splits(self, bs):
            return SPLITS

    @wraps(base_init)
    def initialize(self, model_runner, skip_prefill=False, kv_indptr_buf=None):
        base_init(self, model_runner, skip_prefill, kv_indptr_buf)
        if not model_runner.is_draft_worker or skip_prefill:
            return
        self.probe_extension_layer = None
        native = self.extend_attention_fwd
        splitter = None

        def dispatch(q, k, v, out, keys, values, qo, kv, indices, mask, causal, mask_indptr, width,
                     k_scale, v_scale, scale, **options):
            nonlocal splitter
            params = (q, k, v, out, keys, values, qo, kv, indices, mask, causal, mask_indptr, width,
                      k_scale, v_scale, scale)
            layer = self.probe_extension_layer
            if layer is None:
                return native(*params, **options)
            route = scope["capture"] or scope["route"]
            hq, hkv, dim = q.shape[1], k.shape[1], q.shape[2]
            assert route in ROUTES and qo.numel() == kv.numel() == 2 and width == verify_width
            assert q.shape[0] == k.shape[0] == v.shape[0] == verify_width and dim == v.shape[2]
            assert self.dcp_size == self.topk == self.page_size == 1 and not self.enable_deterministic
            assert causal and mask is None and k_scale == v_scale == 1.0
            assert options["page_size"] == 1 and options["sliding_window_size"] == -1
            assert all(options.get(key) is None for key in ("sinks", "score_mod", "aux_tensors", "window_kv_offsets"))
            assert all(x.dtype == torch.bfloat16 for x in (q, k, v, keys, values, out))
            if scope["capture"] and torch.cuda.is_current_stream_capturing():
                dispatch_shapes.add((route, layer, q.shape[0], hq, hkv, dim))
                scope["captured_indices"][route] = (qo, kv, indices)
            if route == "extend":
                return native(*params, **options)
            assert verify_mla.can_handle(
                q, k, v, keys, values, qo, kv, indices, mask, causal, mask_indptr, width,
                logit_cap=options["logit_cap"], xai_temperature_len=options["xai_temperature_len"],
            )
            if splitter is None:
                heads, tokens, warps = verify_mla.block_config(dim)
                splitter = FP32Split(1, hq, dim, dim, verify_width, device=q.device, block_h=heads, block_n=tokens,
                                     num_warps=warps, kv_group_num=hq // hkv)
            return splitter(q, k, v, keys, values, qo, kv, indices, scale, o_out=out, is_causal=True)

        self.extend_attention_fwd = dispatch

    @wraps(base_forward)
    def forward(self, q, k, v, layer, batch, *args, **kwargs):
        if not getattr(self, "is_draft_runner", False) or not batch.forward_mode.is_draft_extend_v2():
            return base_forward(self, q, k, v, layer, batch, *args, **kwargs)
        self.probe_extension_layer = layer.layer_id
        try:
            return base_forward(self, q, k, v, layer, batch, *args, **kwargs)
        finally:
            self.probe_extension_layer = None

    @wraps(base_capture)
    def capture(self, size, *args, **kwargs):
        assert size == 1 and self.captured_req_width == verify_width
        try:
            for route in ROUTES:
                scope["capture"] = route
                base_capture(self, size, *args, **kwargs)
        finally:
            scope["capture"] = None

    @wraps(base_key)
    def graph_key(self, *args, **kwargs):
        return replace(base_key(self, *args, **kwargs), variant_label=scope["capture"] or scope["route"])

    TritonAttnBackend.__init__ = initialize
    TritonAttnBackend.forward_extend = forward
    EAGLEDraftExtendCudaGraphRunner.capture_one_shape = capture
    EAGLEDraftExtendCudaGraphRunner._make_graph_key = graph_key
    return dispatch_shapes
