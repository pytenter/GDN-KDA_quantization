"""Warm a genuine long KV cache with bounded prefill workspace when a single extend will not fit."""
from unittest.mock import patch

import torch


def chunked_bank(base, kind, size):
    class ChunkBank(base):
        def __enter__(self):
            super().__enter__()
            extend = self.wrapper.extend

            def run(reqs):
                assert len(reqs)==1
                req=reqs[0]
                total=len(req.origin_input_ids)
                if total<=size:
                    return extend(reqs)
                carry = {}
                original_hook=self.hook
                reference_index={}
                def hook(name, native, dispatcher, kw):
                    assert name=="extend"
                    i=self.layer
                    def restore_and_run(dispatcher, **actual):
                        state=actual["ssm_states"]
                        assert state.dtype==torch.float32 and state.shape[0]==1
                        if i in carry:
                            state.copy_(carry[i])
                        result=native(dispatcher, **actual)
                        carry[i]=state
                        return result
                    return original_hook(name,restore_and_run,dispatcher,kw)
                with patch.object(self,"hook",hook):
                    for start in range(0,total,size):
                        end=min(total,start+size)
                        if start:
                            pool=self.runner.req_to_token_pool
                            assert req.kv.req_pool_idx==reference_index["row"] and req.kv.kv_allocated_len>=start
                            req.prefix_indices=pool.req_to_token[req.kv.req_pool_idx,:start].clone()
                            self.writes.clear()
                            if kind=="gdn":
                                for codec in self.codecs.values():
                                    codec.packed=None
                            else:
                                self.values.clear()
                                self.calls.clear()
                                self.first.clear()
                        req.set_extend_range(start,end)
                        result=extend(reqs)
                        if not start:
                            reference_index["row"]=req.kv.req_pool_idx
                        assert set(carry)==set(self.layers)
                # Only the final compact slot participates in decode. Interim packed
                # observations were discarded; each next prefill chunk used native FP32.
                carry.clear()
                return result
            self.stack.enter_context(patch.object(self.wrapper,"extend",run))
            return self
    return ChunkBank
