"""Stage the final target full-attention query and commit only the accepted row."""
import torch
import triton
import triton.language as tl

from ranking import select_blocks


@triton.jit
def _commit_query(Query, Position, Request, Prefix, Index, Out, Pos, Req, Row, Len,
                  WIDTH: tl.constexpr):
    row = tl.load(Index).to(tl.int32)
    lane = tl.arange(0, WIDTH)
    valid = (row >= 0) & (row < 4)
    values = tl.load(Query + row * WIDTH + lane, valid, other=0)
    tl.store(Out + lane, values)
    tl.store(Pos, tl.load(Position + row, valid, other=-1))
    tl.store(Req, tl.load(Request))
    tl.store(Row, row)
    tl.store(Len, tl.load(Prefix + 1) + row + 1)


class TargetGuide:
    def stage(self, backend, q, layer, batch):
        assert q.dtype == torch.bfloat16 and q.shape[0] == 4 and batch.positions.numel() == 4
        assert (layer.tp_q_head_num, layer.qk_head_dim) == (16, 256)
        self.cache = backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        assert self.cache.shape[1:] == (4, 256) and self.cache.dtype == q.dtype
        self.mapping = backend.req_to_token
        self.scale = float(layer.scaling)
        q = q.contiguous().reshape(4, 16, 256)
        if not hasattr(self, "query"):
            self.query = torch.empty_like(q[:1])
            self.position, self.request, self.row, self.length = (
                torch.empty(1, device=q.device, dtype=torch.long) for _ in range(4))
        self.staged = (q, batch.positions, batch.req_pool_indices, backend.forward_metadata.kv_indptr)

    def commit(self, last_correct_step_indices):
        assert last_correct_step_indices.numel() == 1
        _commit_query[(1,)](*self.staged, last_correct_step_indices, self.query,
                            self.position, self.request, self.row, self.length, 4096, num_warps=8)

    def rank(self, history, draft_cache):
        assert self.cache.data_ptr() != draft_cache.data_ptr()
        torch._assert_async(((self.row >= 0) & (self.row < 4) & (self.position == history - 1)
                             & (self.length == history)).all(), "Target query must be the last accepted input")
        slots = self.mapping[self.request, torch.arange(history, device=self.cache.device)]
        return select_blocks(self.query, self.cache, slots, history, self.position, self.scale)

    def receipt(self):
        return dict(target_layer=31, verify_row=self.row.item(), target_query_position=self.position.item(),
                    target_committed_history=self.length.item(), target_kv_heads=4,
                    target_query_heads=16, head_group_size=4, logical_positions_mapped_to_draft=True)
