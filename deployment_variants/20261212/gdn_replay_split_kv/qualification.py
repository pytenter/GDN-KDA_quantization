"""Compare actual graph replay on fixed candidates and perturb rejected suffixes."""

from hashlib import sha256
import json

from trace_rounds import REQUEST_PREFIX


TRACE_ROUNDS = 18
PLAN = (1, 2, 4, 4, 3, 4, 2)
RING = 16


def install(output, reference, variant):
    from functools import wraps

    import torch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    assert variant in {"clean", "poison"}
    gold = {row["rid"]: row for row in json.loads(reference.read_text())}
    trace = output / "fixed-prefix"
    trace.mkdir(exist_ok=True)
    forward = TpModelWorker.forward_batch_generation
    verify = EAGLEWorkerV2.verify
    index = 0
    current = None
    on_frozen_trajectory = True
    rerun = output.parent / "grouped-check" / "fixed-prefix"

    def digest(tensor):
        raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
        return sha256(memoryview(raw)).hexdigest()

    def state(pool, slots):
        cache = pool.mamba_cache
        assert cache.temporal.shape[0] == 24 and cache.temporal.dtype == torch.float32
        assert cache.intermediate_ssm is None and pool.linear_replayssm_cache_len == RING
        rows = []
        for slot in slots:
            wp, base, flush = (int(getattr(pool, f"replayssm_{name}")[slot])
                               for name in ("write_pos", "cache_base", "is_flush"))
            ring = torch.arange(base, base + wp, device=cache.temporal.device) % RING
            row = dict(slot=slot, write_pos=wp, cache_base=base, flush=flush, layers={})
            for layer in (0, cache.temporal.shape[0] - 1):
                tensors = {name: getattr(cache, f"replayssm_{name}")[layer, slot]
                           for name in ("k", "d", "rawk", "rawv", "g", "beta")}
                row["layers"][str(layer)] = {
                    "checkpoint": digest(cache.temporal[layer, slot]),
                    "conv": [digest(t[layer, slot]) for t in cache.conv],
                    "valid_records": {
                        name: digest(t.index_select(-1 if name in ("g", "beta") else -2, ring))
                        for name, t in tensors.items()
                    },
                }
            rows.append(row)
        return rows

    @wraps(forward)
    def take_logits(self, *args, **kwargs):
        if current is None or not kwargs.get("is_verify"):
            return forward(self, *args, **kwargs)
        runner = self.model_runner
        graph = runner.decode_cuda_graph_runner
        attention = graph._replay_attn_backend().full_attn_backend
        prior_calls = attention.replay_split_counters[1].tolist()
        result = forward(self, *args, **kwargs)
        batch = kwargs["forward_batch"]
        curr_calls = attention.replay_split_counters[1].tolist()
        current["attention_layer_replays"] = [b - a for a, b in zip(prior_calls, curr_calls, strict=True)]
        assert current["attention_layer_replays"] == [1] * 8
        current["shape"] = dict(graph=bool(result.can_run_cuda_graph), graph_bs=int(graph.bs),
                                real_bs=int(graph.raw_bs), query_rows=int(graph.raw_num_token))
        assert current["shape"] == dict(graph=True, graph_bs=2, real_bs=2, query_rows=8)
        current["logits"] = result.logits_output.next_token_logits.detach().cpu()
        assert current["logits"].shape[0] == 8
        shadow = getattr(attention, "replay_split_shadow", None)
        current["shadow_attention"] = shadow[1].tolist() if shadow is not None else None
        bounds = attention.kv_indptr[:3].tolist()
        seq_lens = batch.seq_lens[:2].tolist()
        assert not attention.kv_index_translator.is_translating
        prefix_indices = attention.cuda_graph_kv_indices
        pool = runner.req_to_token_pool
        current["prefix"] = []
        for row, slot in enumerate(batch.req_pool_indices[:2].tolist()):
            first, last = bounds[row:row + 2]
            length = last - first
            assert length == seq_lens[row] == current["candidate_positions"][row][0]
            actual = prefix_indices[first:last]
            expected = pool.req_to_token[slot, :length]
            assert torch.equal(actual, expected), (slot, length)
            current["prefix"].append(dict(length=length, physical_index_sha256=digest(actual)))
        return result

    @wraps(verify)
    def fixed_candidates(self, batch, *args, **kwargs):
        nonlocal index, current, on_frozen_trajectory
        ids = [req.rid for req in batch.reqs]
        if (index >= TRACE_ROUNDS or len(ids) != 2
                or not all(rid.startswith(REQUEST_PREFIX) for rid in ids)):
            return verify(self, batch, *args, **kwargs)
        runner = self.target_worker.model_runner
        req_pool = runner.req_to_token_pool
        slots = req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices)).tolist()
        spec = batch.spec_info
        draft = spec.draft_token.view(2, 4)
        native = draft.tolist()
        positions = spec.positions.view(2, 4).tolist()
        current = dict(round=index, ids=ids, candidate_positions=positions, candidates=[],
                       native_candidates=native, planned_submit=[], state_before=state(req_pool.mamba_pool, slots),
                       frozen_trajectory=on_frozen_trajectory)
        source_frame = None
        if variant == "poison":
            source_frame = torch.load(rerun / f"{index:03d}.pt", weights_only=True)
            assert source_frame["ids"] == ids and source_frame["candidate_positions"] == positions
            current["frozen_trajectory"] = source_frame["frozen_trajectory"]
        for row, rid in enumerate(ids):
            if source_frame is not None:
                proposed = source_frame["candidates"][row].copy()
                length = source_frame["submitted"][row]
                bonus = int(source_frame["logits"][row * 4 + length - 1].argmax())
                for after in range(length, 4):
                    proposed[after] = next(token for token in (3, 4, 5) if token not in (bonus, proposed[after]))
            elif on_frozen_trajectory:
                source = gold[rid]
                start = positions[row][0] - source["prompt_tokens"]
                proposed = source["output_ids"][start:start + 4]
                assert start >= 0 and len(proposed) == 4 and proposed[0] == native[row][0], (
                    rid, start, proposed, native[row],
                )
                length = PLAN[(index + 2 * row) % len(PLAN)]
                if length < 4:
                    proposed[length] = 1 if proposed[length] != 1 else 2
            else:
                proposed = native[row]
                length = None
            assert proposed[0] == native[row][0]
            current["candidates"].append(proposed)
            current["planned_submit"].append(length)
        draft.copy_(draft.new_tensor(current["candidates"]))
        result = verify(self, batch, *args, **kwargs)
        current["submitted"] = result.accept_lens.tolist()
        current["state_after"] = state(req_pool.mamba_pool, slots)
        current["new_seq_lens"] = result.new_seq_lens.tolist()
        torch.save(current, trace / f"{index:03d}.pt")
        if variant == "poison":
            assert current["submitted"] == current["planned_submit"], (
                index, current["submitted"], current["planned_submit"],
            )
        elif on_frozen_trajectory:
            bonus_matches = all(
                int(current["logits"][row * 4 + length - 1].argmax())
                == gold[rid]["output_ids"][positions[row][0] - gold[rid]["prompt_tokens"] + length]
                for row, (length, rid) in enumerate(zip(current["submitted"], ids, strict=True))
            )
            on_frozen_trajectory = current["submitted"] == current["planned_submit"] and bonus_matches
        for row, accepted in enumerate(current["submitted"]):
            old, new = current["state_before"][row], current["state_after"][row]
            pos = accepted if old["flush"] else old["write_pos"] + accepted
            base = (old["cache_base"] + old["write_pos"]) % RING if old["flush"] else old["cache_base"]
            assert (new["write_pos"], new["cache_base"], new["flush"]) == (pos, base, int(pos + 8 > RING))
            assert current["new_seq_lens"][row] == positions[row][0] + accepted
        print("FIXED_PREFIX", index, current["submitted"], [row["flush"] for row in current["state_before"]],
              flush=True)
        index += 1
        current = None
        return result

    TpModelWorker.forward_batch_generation = take_logits
    EAGLEWorkerV2.verify = fixed_candidates
