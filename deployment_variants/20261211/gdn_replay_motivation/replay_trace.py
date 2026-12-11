"""Collect layer-0 recurrent inputs and qualify a shared linear candidate trace."""

from collections import Counter
import json
import os
from pathlib import Path

import torch


def install():
    from sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode import _launch_gdn_exact_fold
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    root = Path(os.environ["MOTIVATION_TRACE"])
    config = os.environ["MOTIVATION_CONFIG"]
    reference = os.environ.get("MOTIVATION_REFERENCE")
    ref = Path(reference) if reference else None
    round_id = 0
    committed = 1
    frame = None
    gold = None
    if ref is not None and ref.is_file():
        gold = json.loads(ref.read_text().splitlines()[0])["requests"][0]["output"]

    def tensor_state(q, k, v, a, b, A_log, dt_bias, state):
        return {name: value.detach().cpu() for name, value in {
            "q": q.reshape(-1, 16, 128).contiguous(),
            "k": k.reshape(-1, 16, 128).contiguous(),
            "v": v.reshape(-1, 32, 128).contiguous(),
            "a": a.reshape(-1, 32).contiguous(), "b": b.reshape(-1, 32).contiguous(),
            "A_log": A_log, "dt_bias": dt_bias, "initial": state,
        }.items()}

    target_verify = GDNKernelDispatcher.target_verify

    def take_snapshot(self, **kwargs):
        if frame is not None:
            frame["paths"]["snapshot"] += 1
            if frame["paths"]["snapshot"] == 1:
                slot = kwargs["cache_indices"][0].long()
                frame["layer"] = tensor_state(
                    *(kwargs[name] for name in ("q","k","v","a","b","A_log","dt_bias")),
                    kwargs["ssm_states"][slot:slot+1],
                )
        result = target_verify(self, **kwargs)
        if frame is not None and frame["paths"]["snapshot"] == 1:
            frame["layer"]["verify_out"] = result.detach().cpu()
        return result

    GDNKernelDispatcher.target_verify = take_snapshot
    periodic = GDNAttnBackend._replayssm_target_verify

    def take_replay(self, **kwargs):
        if frame is not None:
            frame["paths"]["replay"] += 1
            if frame["paths"]["replay"] == 1:
                pool, cache = kwargs["mamba_pool"], kwargs["layer_cache"]
                slot = int(kwargs["cache_indices"][0])
                before = {key: int(getattr(pool, "replayssm_" + key)[slot])
                          for key in ("write_pos", "cache_base", "is_flush")}
                assert kwargs["draft_token_num"] == 4 and cache.intermediate_ssm is None
                cp = cache.temporal[slot:slot+1].clone()
                h = cache.replayssm_k.shape[1]
                if before["write_pos"]:
                    slices = [getattr(cache, "replayssm_"+name)[slot:slot+1]
                              for name in ("rawv","rawk","g","beta")]
                    zero = kwargs["cache_indices"][:1].new_zeros(1)
                    flush = pool.replayssm_is_flush.new_ones(1)
                    _launch_gdn_exact_fold(cp, *slices, kwargs["query_start_loc"][:2], zero,
                                          pool.replayssm_write_pos[slot:slot+1],
                                          pool.replayssm_cache_base[slot:slot+1], flush,
                                          16, True, -1, h)
                frame["ring_before"] = before
                frame["ring_slot"] = slot
                frame["pool"] = pool
                layer = kwargs["layer"]
                frame["layer"] = tensor_state(
                    *(kwargs[name] for name in ("query","key","value","a","b")),
                    layer.A_log, layer.dt_bias, cp,
                )
        result = periodic(self, **kwargs)
        if frame is not None and frame["paths"]["replay"] == 1:
            frame["layer"]["verify_out"] = result.detach().cpu()
        return result

    GDNAttnBackend._replayssm_target_verify = take_replay
    target_forward = TpModelWorker.forward_batch_generation

    def take_logits(self, *args, **kwargs):
        result = target_forward(self, *args, **kwargs)
        if frame is not None and kwargs.get("is_verify"):
            frame["logits"] = result.logits_output.next_token_logits.detach().cpu()
        return result

    TpModelWorker.forward_batch_generation = take_logits

    verify = EAGLEWorkerV2.verify

    def traced(self, batch, *args, **kwargs):
        nonlocal round_id, committed, frame
        if not (root/"trace.on").is_file() or batch.forward_mode.is_idle():
            return verify(self, batch, *args, **kwargs)
        candidates = batch.spec_info.draft_token.reshape(-1)
        assert len(batch.reqs) == 1 and candidates.numel() == 4
        frame = dict(round=round_id, prior_output_tokens=committed, paths=Counter())
        frame["positions"] = batch.spec_info.positions.tolist()
        native = candidates.tolist()
        if gold is not None:
            accept = (1, 2, 4, 4, 3)[round_id % 5]
            forced = gold[committed:committed+3]
            assert len(forced) == 3
            if accept < 4:
                forced[accept-1] = 1 if forced[accept-1] != 1 else 2
            path = [native[0], *forced]
        elif ref is not None:
            earlier = torch.load(ref / f"round-{round_id:04d}.pt", weights_only=True)
            path = earlier["candidate_ids"]
            assert earlier["positions"] == frame["positions"] and path[0] == native[0], (native, path)
            accept = earlier["accepted"]
        else:
            path = native
            accept = None

        candidates.copy_(candidates.new_tensor(path))
        frame["candidate_ids"] = path
        frame["planned_accepted"] = accept
        result = verify(self, batch, *args, **kwargs)
        actual = int(result.accept_lens[0])
        frame["accepted"] = actual
        frame["graph"] = bool(result.can_run_cuda_graph)
        assert "logits" in frame and frame["logits"].shape[0] == 4
        if config == "B-Snapshot":
            assert frame["paths"] == {"snapshot": 24}, frame["paths"]
        else:
            assert frame["paths"] == {"replay": 24}, frame["paths"]
            pool, slot = frame.pop("pool"), frame.pop("ring_slot")
            frame["ring_after"] = {key: int(getattr(pool, "replayssm_"+key)[slot])
                                   for key in ("write_pos","cache_base","is_flush")}
            old = frame["ring_before"]
            want_wp = actual if old["is_flush"] else old["write_pos"] + actual
            want_base = (old["cache_base"]+old["write_pos"]) % 16 if old["is_flush"] else old["cache_base"]
            assert frame["ring_after"] == dict(write_pos=want_wp, cache_base=want_base, is_flush=int(want_wp+8 > 16))
        frame["paths"] = dict(frame["paths"])
        torch.save(frame, root / f"round-{round_id:04d}.pt")
        print("FIXED_VERIFY", round_id, actual, accept, frame.get("ring_before"), flush=True)
        frame = None
        round_id += 1
        committed += actual
        if ref is not None and gold is None:
            assert actual == accept, (round_id-1, actual, accept)
        return result

    EAGLEWorkerV2.verify = traced
