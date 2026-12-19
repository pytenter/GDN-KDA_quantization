"""Group 2..16 causal Ling target queries over the full MLA prefix on CUDA."""
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

LAYERS = tuple(range(3, 24, 4))
WIDTHS = set()
BACKEND = "CUDA grouped split-KV full-history MLA"
METRICS = {}


def install(shadow=False):
    from sglang.kernels.ops.attention import verify_mla as ops
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    source_sha = sha256(Path(ops.__file__).read_bytes()).hexdigest()
    assert source_sha == "d8616b1648293df806c57e46b1caaecfe31529a01f2e2a78c864cdf1fe7c77ce"
    splits = int(os.getenv("PRO_KDA_VERIFY_SPLITS", "16"))
    block_n = int(os.getenv("PRO_KDA_VERIFY_BLOCK_N", "64"))
    assert splits == 16 and block_n in (32, 64)
    reference = TritonAttnBackend._forward_extend_unified
    engines = {}
    seen = set()
    marker = Path(os.environ["GDN_EVIDENCE"]) / "kda-target-grouped.json"

    class CudaGroupedVerify(ops.VerifyMLA):
        def _alloc(self, max_bs):
            self.max_bs = max_bs
            shape = max_bs, self.h_q, ops.MAX_N_SPLITS, self.l_pad
            self.att_out = torch.empty((*shape, self.v_head_dim), device=self.device, dtype=torch.float32)
            self.att_lse = torch.empty(shape, device=self.device, dtype=torch.float32)

        def _num_splits(self, bs):
            return splits

    def verify(backend, q, out, layer, batch, causal, logits_soft_cap, sinks,
               score_mod=None, aux_tensors=None):
        if backend.is_draft_runner or not batch.forward_mode.is_target_verify():
            return reference(backend, q, out, layer, batch, causal, logits_soft_cap, sinks,
                             score_mod=score_mod, aux_tensors=aux_tensors)
        assert backend.use_mla and backend.enable_deterministic
        assert backend.topk == 1 and backend.page_size == backend.dcp_size == 1
        DEPTH=int(batch.spec_info.draft_token_num)
        assert 2<=DEPTH<=16 and causal
        WIDTHS.add((DEPTH,int(layer.layer_id)))
        assert not logits_soft_cap and sinks is None and score_mod is None and aux_tensors is None
        assert layer.layer_id in LAYERS and layer.sliding_window_size in (None,-1)
        assert layer.k_scale is None and layer.v_scale is None
        assert layer.tp_q_head_num == 16 and layer.qk_head_dim == 576 and layer.v_head_dim == 512
        rows = batch.batch_size
        assert q.is_cuda and q.shape[0] == rows * DEPTH and q.dtype == out.dtype == torch.bfloat16
        meta = backend.forward_metadata
        ptr, indices, qo = meta.kv_indptr[:rows+1], meta.kv_indices, meta.qo_indptr[:rows+1]
        append = meta.out_cache_loc_full_physical
        if append is None:
            append = batch.out_cache_loc
        assert append.numel() == rows * DEPTH
        kb, vb = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        assert kb.shape[1:] == (1,576) and vb.shape[1:] == (1,512)
        assert kb.dtype == vb.dtype == torch.bfloat16
        if os.getenv('P2_NUMERIC')=='aligned':
            from numeric_mla import solve
            assert rows==1
            if torch.cuda.is_current_stream_capturing() and layer.layer_id==3: METRICS[DEPTH]=(qo,ptr,indices,append)
            return solve(q,kb,vb,out,ptr,indices,append,layer.scaling,DEPTH)
        # The normal extend path has already written the tentative
        # entries. Gather only those rows for the small causal suffix merge.
        addr = append.reshape(-1).long()
        ke, ve = kb.index_select(0, addr), vb.index_select(0, addr)
        engine = engines.get((backend,DEPTH))
        if engine is None:
            engine = CudaGroupedVerify(backend.req_to_token_pool.size,16,576,512,DEPTH,device=q.device,
                                       block_h=(4 if DEPTH<=4 else 2 if DEPTH<=8 else 1),block_n=block_n,num_warps=8,kv_group_num=16)
            engines[backend,DEPTH] = engine
        engine(q.view(-1,16,576),ke,ve,kb,vb,qo,ptr,indices,layer.scaling,
               o_out=out.view(-1,16,512),is_causal=True)
        if torch.cuda.is_current_stream_capturing() and layer.layer_id==3: METRICS[DEPTH]=(qo,ptr,indices,append)
        if shadow:
            check = torch.empty_like(out)
            reference(backend, q, check, layer, batch, causal, logits_soft_cap, sinks)
            ref, grouped = check.float(), out.float()
            delta = grouped-ref
            prefix = ptr[1:]-ptr[:-1]
            query_lengths = qo[1:]-qo[:-1]
            if rows not in METRICS:
                METRICS[rows] = torch.zeros((24,7),dtype=torch.float32,device=q.device)
            METRICS[rows][layer.layer_id].copy_(torch.stack((
                delta.abs().max(),delta.norm()/ref.norm().clamp_min(1e-12),torch.isfinite(grouped).all().float(),
                prefix.min().float(),prefix.max().float(),query_lengths.min().float(),query_lengths.max().float())))
        seen.add(int(layer.layer_id))
        if seen == set(LAYERS) and not marker.exists():
            marker.write_text(json.dumps(dict(backend=BACKEND,kernel_source_sha256=source_sha,
                all_target_attention_layers=sorted(seen),positions=DEPTH,q_heads=16,kv_heads=1,
                latent_dim=512,rope_dim=64,kv_splits=splits,grouped_heads=engine.block_h,partial_dtype="float32",
                block_n=block_n,shadow_reference=shadow),indent=2)+"\n")
        return out

    TritonAttnBackend._forward_extend_unified = verify
