"""Snapshots from the actual native MTP attention metadata builder."""

from collections import Counter
from functools import wraps
import inspect


def install_full_history_probe():
    """Install in a B diagnostic and return a receipt callback.

    Per-step tensors are copied on device before vLLM updates them in place.
    Calling the returned callback transfers the last snapshots to CPU.
    """
    from vllm import envs
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    if envs.VLLM_USE_V2_MODEL_RUNNER is not False:
        raise RuntimeError("Native MTP receipt requires the V1 model runner")
    original_propose = SpecDecodeBaseProposer.propose
    original_build = SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata
    signature = inspect.signature(original_propose)
    counts = Counter()
    snapshots = {}
    active = None
    rejected = None

    @wraps(original_propose)
    def propose(self, *args, **kwargs):
        nonlocal active, rejected
        if self.method != "mtp":
            return original_propose(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        rejected = bound.arguments["num_rejected_tokens_gpu"]
        active = self
        try:
            return original_propose(self, *args, **kwargs)
        finally:
            active = rejected = None

    @wraps(original_build)
    def build(self, common_attn_metadata, draft_index=0):
        groups, layers = original_build(self, common_attn_metadata, draft_index)
        if active is self:
            lengths = common_attn_metadata.seq_lens.clone()
            # Packed pass 0 includes trailing rejected rows. Causal attention
            # for its sampled row ends at the accepted prefix. Later passes
            # use the updated physical context and include draft positions.
            visible = lengths
            if draft_index == 0 and rejected is not None:
                visible = lengths - rejected
            counts[draft_index] += 1
            snapshots[draft_index] = (
                lengths, visible, common_attn_metadata.max_query_len,
                [type(group).__name__ for group in groups], sorted(layers),
            )
        return groups, layers

    SpecDecodeBaseProposer.propose = propose
    SpecDecodeBaseProposer.build_per_group_and_layer_attn_metadata = build

    def receipt():
        return {
            "source": "native_vllm_draft_attention_metadata",
            "calls": dict(counts),
            "latest_by_step": {
                step: dict(scheduled_lengths=lengths.tolist(), sampled_visible_lengths=visible.tolist(),
                           max_query_len=q, attention_types=classes, layers=layers)
                for step, (lengths, visible, q, classes, layers) in snapshots.items()
            },
        }

    return receipt
