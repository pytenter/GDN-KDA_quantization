"""Opt in to candidate-shared GDN attention in an isolated worker process."""

from pathlib import Path
import sys


VARIANTS = Path(__file__).resolve().parent.parent
sys.path[1:1] = [str(VARIANTS / "pro6000_vllm_lq_fast_f"),
                 str(VARIANTS / "pro6000_vllm_lq")]

import fast_rift
from grouped_draft_attention import indexed_attention as original_indexed
from grouped_stage0 import indexed_attention as shared_stage0


def dispatch(query, keys, values, logical, physical, query_positions, query_requests,
             scale, *, compensate=False):
    # Fast F uses four packed query positions per request only at stage 0.
    candidate_rows = query.shape[0] == 4 * logical.shape[0]
    gdn_heads = query.shape[1:] == (16, 256) and keys.shape[2:] == (4, 256)
    attention = shared_stage0 if candidate_rows and gdn_heads else original_indexed
    return attention(query, keys, values, logical, physical, query_positions, query_requests,
                     scale, compensate=compensate)


def install_target_guided(model, budget=2048):
    if model != "gdn" or budget != 2048:
        raise ValueError("The candidate-sharing prototype is only for GDN F2048")
    fast_rift.indexed_attention = dispatch
    return fast_rift.install_target_guided(model, budget)
