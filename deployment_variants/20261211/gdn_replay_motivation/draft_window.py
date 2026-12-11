"""Apply an identical positional window to all draft KV heads."""

from copy import copy
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

BUDGET = 2048
SINK = 4


@triton.jit
def compact_window(NativePtr, NativeSlots, ShortPtr, ShortSlots, SUFFIX: tl.constexpr,
                   CAP: tl.constexpr, ANCHORS: tl.constexpr, BLOCK: tl.constexpr):
    length = tl.load(NativePtr + 1)
    history = tl.maximum(0, length - SUFFIX)
    private = length - history
    kept = tl.minimum(history, CAP)
    positions = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    recent = tl.where(positions < ANCHORS, positions, history - kept + positions)
    source = tl.where(history <= CAP, positions, recent)
    slots = tl.load(NativeSlots + source, mask=positions < kept + private, other=0)
    tl.store(ShortSlots + positions, slots, mask=positions < kept + private)
    if tl.program_id(0) == 0:
        tl.store(ShortPtr, 0)
        tl.store(ShortPtr + 1, kept + private)


def install():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend, TritonMultiStepDraftBackend
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    constructor = TritonMultiStepDraftBackend.__init__
    reads = {}
    audited = set()
    output = os.environ.get("MOTIVATION_WINDOW_AUDIT")

    def init(self, *args, **kwargs):
        constructor(self, *args, **kwargs)
        for suffix, backend in enumerate(self.attn_backends, 1):
            backend.motivation_draft_suffix = suffix

    TritonMultiStepDraftBackend.__init__ = init

    def route(name):
        original = getattr(TritonAttnBackend, name)
        is_decode = name == "forward_decode"

        def limited(self, q, k, v, layer, batch, *args, **kwargs):
            if not self.is_draft_runner or (not is_decode and not batch.forward_mode.is_draft_extend_v2()):
                return original(self, q, k, v, layer, batch, *args, **kwargs)
            assert batch.batch_size == 1 and not self.use_mla
            assert layer.sliding_window_size in (None, -1)
            native = self.forward_metadata
            assert native.kv_indptr.numel() == 2
            assert native.custom_mask is None and not self.enable_deterministic
            suffix = self.motivation_draft_suffix if is_decode else 0
            if not hasattr(self, "motivation_draft_window"):
                self.motivation_draft_window = (
                    torch.empty_like(native.kv_indptr),
                    native.kv_indices.new_empty(BUDGET+suffix),
                )
            short_ptr, short_slots = self.motivation_draft_window
            compact_window[(triton.cdiv(BUDGET+suffix, 256),)](
                native.kv_indptr, native.kv_indices, short_ptr, short_slots, suffix, BUDGET, SINK, 256
            )
            restricted = copy(native)
            restricted.kv_indptr = short_ptr
            restricted.kv_indices = short_slots
            if is_decode:
                restricted.num_kv_splits = torch.empty_like(native.num_kv_splits)
                self.get_num_kv_splits(restricted.num_kv_splits, short_ptr[1:])
            if output:
                reads[f"draft_decode_{suffix}" if is_decode else "draft_append"] = (
                    native.kv_indptr, native.kv_indices, short_ptr, short_slots, suffix,
                )
            self.forward_metadata = restricted
            try:
                return original(self, q, k, v, layer, batch, *args, **kwargs)
            finally:
                self.forward_metadata = native

        setattr(TritonAttnBackend, name, limited)

    route("forward_decode")
    route("forward_extend")

    if output:
        def after(method):
            original = getattr(EagleDraftWorker, method)
            expected = {"draft_decode_1", "draft_decode_2"} if method == "draft" else {"draft_append"}

            def examine(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                for name, (full_ptr, full, short_ptr, short, suffix) in reads.items():
                    if name in audited or name not in expected:
                        continue
                    original_size = int(full_ptr[1])
                    history = original_size - suffix
                    if history <= BUDGET:
                        continue
                    positions = list(range(SINK)) + list(range(history - (BUDGET-SINK), history+suffix))
                    assert len(set(positions)) == BUDGET+suffix
                    assert int(short_ptr[1]) == BUDGET+suffix
                    idx = torch.tensor(positions, dtype=torch.long, device=full.device)
                    # Capture metadata can slice the index buffer to the dummy
                    # history. Its storage holds the live scheduler indices.
                    live_indices = full.as_strided((original_size,), (1,), full.storage_offset())
                    assert torch.equal(short[:BUDGET+suffix], live_indices[idx])
                    audited.add(name)
                    with Path(output).open("a") as stream:
                        stream.write(json.dumps(dict(path=name, full_history=history, physical_read_slots=int(short_ptr[1]),
                            sink=SINK, logical_history=BUDGET, temporary_suffix=suffix,
                            logical_positions=positions, physical_slots_match=True)) + "\n")
                return result

            setattr(EagleDraftWorker, method, examine)

        after("draft")
        after("_draft_extend_for_decode")
