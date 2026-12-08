"""Author LeapQuant state for the native vLLM 0.30 Ling/Bailing V3 KDA layer."""

from functools import wraps


def install_ling(max_rows, *, trace=False):
    """Install before building the Ling engine, with prefix caching disabled."""
    import torch
    import vllm
    from leapquant import kernels
    from leapquant.state import get_state
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.model_executor.models import bailing_moe_v3 as ling

    from gdn_verify import decode_author, enable_trace, verify_chain

    if vllm.__version__ != "0.30.0" or int(max_rows) < 1:
        raise RuntimeError("The Ling adapter requires vLLM 0.30.0 and a positive row budget")
    layer_class = ling.BailingMoeV3KimiDeltaAttention
    if getattr(layer_class, "_experiment_lq_installed", False):
        raise RuntimeError("The Ling LeapQuant adapter is already installed")

    # Keep the pinned author's kernel math and reduce only SM120 launch geometry.
    make_step, make_flush = kernels.make_kda_step, kernels.make_flush

    @wraps(make_step)
    def kda_step_sm120(*args, **kwargs):
        kwargs.update(NSTAGE=2, NSTAGEQ=2, NCG=1, NNW=2)
        return make_step(*args, **kwargs)

    @wraps(make_flush)
    def kda_flush_sm120(*args, **kwargs):
        if kwargs.get("KDA"):
            kwargs.update(NCG=1)
        return make_flush(*args, **kwargs)

    kernels.make_kda_step = kda_step_sm120
    kernels.make_flush = kda_flush_sm120
    if trace:
        enable_trace()

    def forward(self, hidden_states, positions, output):
        # Exact Bailing V3 projections and output path. The existing custom op
        # carries raw logits so the author's step forms the KDA gate and beta.
        size = self.projection_size_per_partition
        if self.separate_b_proj:
            q, k, v = self.qkv_proj(hidden_states)[0].split(size, dim=-1)
            raw_beta = self.b_proj(hidden_states)[0]
        else:
            q, k, v, raw_beta = self.qkvb_proj(hidden_states)[0].split(
                (size, size, size, self.local_num_heads), dim=-1
            )
        raw_gate = self.f_proj(hidden_states)[0].reshape(
            1, -1, self.local_num_heads, self.head_dim
        )
        output_gate = self.g_proj(hidden_states)[0].reshape(
            -1, self.local_num_heads, self.head_dim
        )
        core_out = hidden_states.new_zeros((1, hidden_states.size(0), self.local_num_heads, self.head_dim))
        torch.ops.vllm.bailing_v3_kda_attention(
            q, k, v, raw_gate, raw_beta.unsqueeze(0), core_out, self.prefix
        )
        output[:] = self.o_proj(self.o_norm(core_out, output_gate).flatten(2).squeeze(0))[0]

    def attention(self, q_proj_states, k_proj_states, v_proj_states, g1, beta, core_attn_out):
        meta = ling.get_forward_context().attn_metadata
        md = meta.get(self.prefix) if isinstance(meta, dict) else None
        if md is None or md.num_actual_tokens == 0:
            return
        if self.tp_size != 1 or self.head_dim != 128:
            raise RuntimeError("This adapter is qualified for TP1 and 128-wide Ling KDA heads")
        lower = self.lower_bound if self.safe_gate else None
        if lower is not None and float(lower) >= 0:
            raise RuntimeError("Expected a negative bound for Ling's bounded KDA gate")
        conv, ssm = self.kv_cache
        # Native Bailing's FLA stores transposed [V,K] recurrence. Do not adapt
        # the GLM projections or infer gate semantics from the author plugin.
        ssm = ssm[..., : self.head_dim]
        state = get_state(self, ssm, H=self.local_num_heads, kda=True,
                          gate_lower_bound=float(lower) if lower is not None else 0.0,
                          nmax=max_rows)
        if not ling.is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        rings = conv.chunk(3, dim=-2)
        linears = (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        weights = tuple(p.weight.view(p.weight.size(0), p.weight.size(2)) for p in linears)
        biases = tuple(p.bias for p in linears)
        n = md.num_actual_tokens
        projections = tuple(x[:n] for x in (q_proj_states, k_proj_states, v_proj_states))
        raw_g, raw_beta = g1[0, :n], beta[0, :n]
        a_log = self.A_log.reshape(-1)

        def select(indices):
            if indices is None:
                return projections, raw_g, raw_beta
            return (tuple(x.index_select(0, indices) for x in projections),
                    raw_g.index_select(0, indices), raw_beta.index_select(0, indices))

        def convolve_step(qkv, slots, **kwargs):
            return tuple(ling.causal_conv1d_update(
                x, ring, w, b, activation="silu", conv_state_indices=slots, **kwargs
            ) for x, ring, w, b in zip(qkv, rings, weights, biases))

        def author_inputs(conv_out, gate, betas):
            # Compiled vLLM can keep projection outputs in FP32 until the
            # custom-op boundary. The pinned author's step consumes BF16
            # raw Q/K/V, f_proj and beta logits in both graph and eager runs.
            return (torch.cat(conv_out, dim=-1).to(torch.bfloat16),
                    gate.to(torch.bfloat16).contiguous(),
                    betas.to(torch.bfloat16).contiguous())

        ordinary_indices = None
        if md.num_spec_decodes:
            spec_slots = md.spec_state_indices_tensor
            starts = md.spec_query_start_loc
            spec_indices = md.spec_token_indx if md.num_prefills else None
            qkv, gate, betas = select(spec_indices)
            conv_out = convolve_step(
                qkv, spec_slots[:md.num_spec_decodes, 0],
                num_accepted_tokens=md.num_accepted_tokens, query_start_loc=starts,
                max_query_len=spec_slots.size(-1), validate_data=False,
            )
            readout = verify_chain(
                state, ssm, *author_inputs(conv_out, gate, betas),
                a_log, self.dt_bias, spec_slots[:md.num_spec_decodes],
                starts[:md.num_spec_decodes + 1], md.num_accepted_tokens[:md.num_spec_decodes],
            )
            if spec_indices is None:
                core_attn_out[0, :readout.size(0)].copy_(readout)
                return
            core_attn_out[0].index_copy_(0, spec_indices, readout)
            ordinary_indices = md.non_spec_token_indx

        slots = md.non_spec_state_indices_tensor
        qkv, gate, betas = select(ordinary_indices)
        out = core_attn_out[0, :qkv[0].size(0)]
        if ordinary_indices is not None:
            out = torch.empty_like(out)
        if md.num_prefills:
            starts = md.non_spec_query_start_loc
            conv_out = tuple(ling.causal_conv1d_fn(
                x.transpose(0, 1), w, b, activation="silu", conv_states=ring,
                has_initial_state=md.has_initial_state, cache_indices=slots,
                query_start_loc=starts, metadata=md,
            ).transpose(0, 1) for x, ring, w, b in zip(qkv, rings, weights, biases))
            nd = md.num_decode_tokens
            if nd:
                inputs = author_inputs([x[:nd] for x in conv_out], gate[:nd], betas[:nd])
                decode_author(state, ssm, *inputs, a_log, self.dt_bias,
                              slots[:nd].to(torch.int32).contiguous(), out[:nd], "ordinary")
            prefill_slots = md.prefill_state_indices[:md.num_prefills]
            prior = md.prefill_has_initial_state[:md.num_prefills]
            locations = md.prefill_query_start_loc[:md.num_prefills + 1]
            state.dequantize(ssm, prefill_slots[prior].contiguous())
            ssm.index_fill_(0, prefill_slots[~prior].long(), 0)
            shape = (1, -1, self.local_num_heads, self.head_dim)
            pq, pk, pv = (x[nd:].reshape(shape).contiguous() for x in conv_out)
            g = ling.fused_kda_gate(
                gate[nd:].reshape(-1, self.projection_size_per_partition), self.A_log,
                self.head_dim, g_bias=self.dt_bias, lower_bound=lower,
            ).unsqueeze(0)
            po, last_state = ling.chunk_kda(
                q=pq, k=pk, v=pv, g=g, beta=betas[nd:].float().sigmoid().unsqueeze(0),
                initial_state=ssm.index_select(0, prefill_slots).contiguous(),
                output_final_state=True, use_qk_l2norm_in_kernel=True,
                safe_gate=self.safe_gate, lower_bound=self.lower_bound, cu_seqlens=locations,
            )
            ssm.index_copy_(0, prefill_slots.long(), last_state)
            state.quantize(ssm, prefill_slots.contiguous())
            out[nd:].copy_(po[0])
        elif md.num_decodes:
            slots = slots[:n]
            conv_out = convolve_step(qkv, slots, validate_data=True)
            decode_author(state, ssm, *author_inputs(conv_out, gate, betas),
                          a_log, self.dt_bias, slots.to(torch.int32).contiguous(), out, "ordinary")
        if ordinary_indices is not None:
            core_attn_out[0].index_copy_(0, ordinary_indices, out)

    layer_class.forward = forward
    layer_class._forward = eager_break_during_capture(attention)
    layer_class._experiment_lq_installed = True
