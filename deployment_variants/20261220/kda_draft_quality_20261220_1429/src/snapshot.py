"""Adapted from paired_deep.Snapshot at 005f012. KDA exact-fold owns no GDN circular cursors."""
from hashlib import sha256
def output_limit(tokens, remaining, stops):
    shown = tokens[:remaining]
    for i, token in enumerate(shown):
        if token in stops:
            return shown[:i+1], "eos"
    return shown, "length" if len(tokens) >= remaining else None


class Snapshot:
    """The mutable request state plus candidate-write slots for both KV pools."""

    def __init__(self, torch, worker, batch, prefix, target_layers, draft_layer, full_audit,
                 max_width, ring_length):
        self.torch = torch
        self.req, = batch.reqs
        self.prefix = prefix
        self.full_audit = full_audit
        self.max_width = max_width
        self.ring_length = ring_length
        req_pool = worker.req_to_token_pool
        self.req_row = req_pool.req_to_token[int(batch.req_pool_indices[0])]
        slot = int(req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices))[0])
        self.slot = slot
        self.allocator = worker.token_to_kv_pool_allocator
        assert self.allocator.page_size == 1
        assert self.req.kv.kv_allocated_len >= prefix + max_width
        self.prefix_pages = self.req_row[:prefix].clone()
        suffix = self.req_row[prefix:prefix+max_width].long()
        self.suffix_pages = suffix.clone()
        assert bool((suffix > 0).all()) and len(suffix.unique()) == max_width
        assert not bool(torch.isin(suffix, self.prefix_pages.long()).any())
        self.request_cursors = self.host_cursors()
        self.pool = req_pool.mamba_pool
        assert self.pool.linear_replayssm_cache_len == ring_length and self.pool.replayssm_spec_fold and self.pool.replayssm_is_kda
        cache = self.pool.mamba_cache
        assert cache.intermediate_ssm is None
        self.cursors=tuple(t[slot] for k in ("write_pos","cache_base","is_flush") if (t:=getattr(self.pool,"replayssm_"+k,None)) is not None)
        assert not self.cursors and ring_length>=2*max_width
        state = [item[:, slot] for item in cache.conv] + [cache.temporal[:, slot]]
        state.extend(getattr(cache, f"replayssm_{name}")[:, slot]
                     for name in ("d", "k", "g", "rawv", "rawk", "beta"))
        state.extend(self.cursors)
        state.extend(self.pool._intermediate_conv_window_phys)
        self.state = [(value, value.clone()) for value in state]
        self.pre = cache.temporal[:,slot].clone()
        self.cache=cache

        kv = worker.target_worker.model_runner.token_to_kv_pool
        draft_kv = worker.draft_worker.draft_runner.token_to_kv_pool
        self.kv_buffers = [value for layer in target_layers for value in kv.get_kv_buffer(layer)]
        self.kv_buffers.extend(draft_kv.get_kv_buffer(draft_layer))
        assert len(self.kv_buffers) == 14 and all(x.dtype == torch.bfloat16 for x in self.kv_buffers)
        check_pos = torch.linspace(0, prefix-1, 25, device=suffix.device).long()
        self.check_pages = self.prefix_pages[check_pos].long()
        self.suffix = [(value, value[suffix].clone()) for value in self.kv_buffers]
        self.kv_checks = [value[self.check_pages].clone() for value in self.kv_buffers]
        h = sha256()
        for value in [saved for _,saved in self.state] + self.kv_checks:
            h.update(str(value.dtype).encode())
            h.update(value.reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
        self.sha256 = h.hexdigest()
        self.full_sha256 = self.full_kv_hash() if full_audit else None

    def full_kv_hash(self):
        h = sha256()
        pages = self.prefix_pages.long()
        for value in self.kv_buffers:
            h.update(value[pages].reshape(-1).contiguous().view(self.torch.uint8).cpu().numpy())
        return h.hexdigest()

    def host_cursors(self):
        req = self.req
        return (req.kv.kv_allocated_len, req.kv.kv_committed_len, req.decode_batch_idx,
                len(req.output_ids), self.allocator.available_size())

    def ring(self):
        return tuple(value.item() for value in self.cursors)

    def restore(self):
        self.req_row[self.prefix:self.prefix+self.max_width].copy_(self.suffix_pages)
        for dst, src in self.state:
            dst.copy_(src)
        for buffer, saved in self.suffix:
            buffer[self.suffix_pages] = saved

    def check(self):
        assert self.host_cursors() == self.request_cursors
        assert self.torch.equal(self.req_row[:self.prefix], self.prefix_pages)
        assert all(self.torch.equal(buffer[self.check_pages], expected)
                   for buffer, expected in zip(self.kv_buffers, self.kv_checks, strict=True))
        assert all(self.torch.equal(dest.contiguous().view(self.torch.uint8), saved.contiguous().view(self.torch.uint8)) for dest, saved in self.state)
        if self.full_audit:
            assert self.full_kv_hash() == self.full_sha256
