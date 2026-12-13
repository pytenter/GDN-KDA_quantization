"""Use the stock FlashInfer page planner only for the target's four-position graph."""

from collections import Counter
from functools import wraps
from math import ceil
import os


def register_fp32_output():
    import torch
    from flashinfer.jit import utils

    # FA2 has a native sizeof(DTypeO)==4 stores branch and puts its split
    # scratch in DTypeO*. This installed JIT omits float32 from URI/type maps.
    assert utils.dtype_map.setdefault(torch.float32, "float") == "float"
    assert utils.filename_safe_dtype_map.setdefault(torch.float32, "f32") == "f32"


def install_live():
    import attention

    native = attention.install

    @wraps(native)
    def install(route, output, diagnostic):
        native(route, output, diagnostic)
        dispatch(output)

    attention.install = install


def dispatch(output):
    import flashinfer
    import torch
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.managers.scheduler import Scheduler
    from runner import write

    register_fp32_output()
    name = os.environ["GDN_TUNE_ROUTE"]
    assert name in {"upstream-default", "upstream-16"}
    fixed = name == "upstream-16"
    initialize = TritonAttnBackend.__init__
    metadata = TritonAttnBackend.init_forward_metadata_out_graph
    state = Scheduler.get_internal_state
    geometry = None
    plans = Counter()
    captured_layers = set()

    @wraps(initialize)
    def init(self, model_runner, *args, **kwargs):
        initialize(self, model_runner, *args, **kwargs)
        if not hasattr(self, "replay_verify_seen"):
            return
        assert not model_runner.is_draft_worker and self.page_size == 1 and self.topk == 1
        assert not self.kv_index_translator.is_translating
        self.tune_flashinfer = None
        self.use_verify_shared_kv = True

        def attention(q, k, v, out, keys, values, qo, kv, indices, mask, causal,
                      mask_indptr, width, ks, vs, scale, **options):
            assert causal and width == 4 and q.shape == (4, 16, 256) and ks == vs == 1.0
            assert q.dtype == keys.dtype == values.dtype == torch.bfloat16
            assert options["sinks"] is None and options["sliding_window_size"] == -1
            assert options["logit_cap"] == 0 and self.replay_verify_layer is not None
            # The configured top-1 tree is a linear causal chain. The
            # original Triton forward already wrote the four suffix slots.
            wrapper, scratch = self.tune_flashinfer
            wrapper._sm_scale = scale
            wrapper.run(q, (keys.unsqueeze(1), values.unsqueeze(1)), out=scratch)
            out.copy_(scratch)
            self.replay_verify_seen = True
            captured_layers.add(self.replay_verify_layer)
            return True

        self.verify_shared_kv_fwd = attention

    @wraps(metadata)
    def update(self, batch, in_capture=False):
        nonlocal geometry
        metadata(self, batch, in_capture)
        if not hasattr(self, "tune_flashinfer") or not batch.forward_mode.is_target_verify():
            return
        assert not torch.cuda.is_current_stream_capturing() and batch.batch_size == 1
        total = int(batch.seq_lens[0]) + 4
        assert 4 < total <= self.max_context_len
        ids = torch.cat((self.cuda_graph_kv_indices[:total - 4], batch.out_cache_loc[:4])).int()
        assert ids.numel() == total
        if self.tune_flashinfer is None:
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                torch.empty(48 * 1024 * 1024, dtype=torch.uint8, device=self.device),
                "NHD", use_cuda_graph=True, backend="fa2",
                qo_indptr_buf=torch.empty(2, dtype=torch.int32, device=self.device),
                paged_kv_indptr_buf=torch.empty(2, dtype=torch.int32, device=self.device),
                paged_kv_indices_buf=torch.empty(self.max_context_len, dtype=torch.int32, device=self.device),
                paged_kv_last_page_len_buf=torch.empty(1, dtype=torch.int32, device=self.device),
            )
            scratch = torch.empty((4, 16, 256), dtype=torch.float32, device=self.device)
            self.tune_flashinfer = wrapper, scratch
        wrapper, _ = self.tune_flashinfer
        configured = ceil(total / 16) if fixed else None
        wrapper.plan(torch.tensor([0, 4], dtype=torch.int32), torch.tensor([0, total], dtype=torch.int32),
                     ids, torch.ones(1, dtype=torch.int32), 16, 4, 256, 1, causal=True,
                     q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.float32,
                     fixed_split_size=configured)
        plan = list(wrapper._plan_info)
        assert plan[13] and plan[14]
        if geometry is None:
            geometry = plan
        assert geometry == plan, "FlashInfer changed CUDA Graph launch geometry"
        size = int(wrapper._pin_memory_int_workspace_buffer[plan[9]:plan[9] + 4].view(torch.int32)[0])
        plans[ceil(total / size)] += 1

    @wraps(state)
    def receipt(self, *args, **kwargs):
        result = state(self, *args, **kwargs)
        write(output / "upstream-live.json", dict(
            backend="FlashInfer FA2 paged append", flashinfer=flashinfer.__version__, route=name,
            actual_plan_histogram=dict(sorted(plans.items())), graph_plan_shape=geometry,
            partial="float32", merge="float32", final_cast="bfloat16",
            layers=sorted(captured_layers), page_size=1, query_rows=4, planning_in_wall=True,
        ))
        return result

    TritonAttnBackend.__init__ = init
    TritonAttnBackend.init_forward_metadata_out_graph = update
    Scheduler.get_internal_state = receipt
