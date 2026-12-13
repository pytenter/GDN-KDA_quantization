"""Observe real proposals, verifier Graph replay, sampling and state commit."""

from array import array
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path

from trace_rounds import REQUEST_PREFIX


def prefix_hash(tokens):
    return sha256(array("I", tokens).tobytes()).hexdigest()


def install(output, input_name, cap):
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative import eagle_worker_common
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
    from detail import install_captures, record_attention, replay_state
    from runner import write

    # Anchor checks use output counts BEFORE the archived fork's verify round.
    # The natural first fork is recovered separately from actual outputs.
    default = {"speed32": [112, 109], "aime30": [469]}[input_name]
    override = os.environ.get("GDN_FORK_ANCHORS")
    anchor = json.loads(override) if override else default
    expected_batch = len(anchor)
    forced = os.environ.get("GDN_FORK_FORCE")
    plan = json.loads(Path(forced).read_text()) if forced else None
    snapshots = install_captures()
    current = None
    outputs = {}
    round_index = 0
    after_fork = False
    traced_points = set()
    target_forward = TpModelWorker.forward_batch_generation
    verify = EAGLEWorkerV2.verify
    sample = eagle_worker_common.eagle_sample
    commit = eagle_worker_common.commit_mamba_states_after_verify
    internal_state = Scheduler.get_internal_state

    def summarize_logits(logits, candidates):
        assert torch.isfinite(logits).all()
        winner = torch.argmax(logits, dim=-1)
        top = logits.topk(2, dim=-1)
        second = torch.where(top.indices[:, 0] == winner, top.indices[:, 1], top.indices[:, 0])
        proposal = [c for row in candidates for c in [*row[1:], row[-1]]]
        token_ids = torch.stack((winner, second, winner.new_tensor(proposal)), dim=-1)
        scores = logits.gather(-1, token_ids).tolist()
        rows = []
        for i, (ids, values) in enumerate(zip(token_ids.tolist(), scores, strict=True)):
            is_bonus_row = i % 4 == 3
            rows.append(dict(top1=ids[0], top2=ids[1], top1_logit=values[0], top2_logit=values[1],
                             margin=values[0] - values[1], proposal=None if is_bonus_row else ids[2],
                             proposal_logit=None if is_bonus_row else values[2]))
        return rows

    @wraps(target_forward)
    def forward(self, *args, **kwargs):
        result = target_forward(self, *args, **kwargs)
        if current is None or not kwargs.get("is_verify"):
            return result
        batch = kwargs["forward_batch"]
        graph = self.model_runner.decode_cuda_graph_runner
        size = len(current["ids"])
        current["graph"] = {
            "active_requests": int(graph.raw_bs), "graph_requests": int(graph.bs),
            "query_rows": int(graph.raw_num_token), "padding": int((graph.bs - graph.raw_bs) * 4),
            "replayed": bool(result.can_run_cuda_graph),
        }
        assert current["graph"] == dict(active_requests=size, graph_requests=size,
                                       query_rows=4 * size, padding=0, replayed=True)
        assert batch.input_ids.view(size, 4).tolist() == current["candidate_ids"]
        assert batch.positions.view(size, 4).tolist() == current["positions"]
        logits = result.logits_output.next_token_logits
        assert logits.shape[0] == 4 * size
        flat_rows = summarize_logits(logits, current["candidate_ids"])
        for row, value in enumerate(flat_rows):
            req, pos = divmod(row, 4)
            value["logits_row"] = row
            value["candidate_position"] = current["positions"][req][pos]
            value["predicted_position"] = value["candidate_position"] + 1
            value["predicted_output_index"] = current["output_before"][req] + pos + 1
        current["logit_rows"] = flat_rows
        if current["point"]:
            point = current["point"]
            # Save exact numerical evidence before any sampling or recurrence commit.
            current["full_logits"] = logits.detach().cpu()
            layers = snapshots.layers[size]
            assert set(layers) == set(range(32))
            current["layer_outputs"] = {
                layer: {key: val.cpu() if val is not None else None for key, val in tensors.items()}
                for layer, tensors in layers.items()
            }
            attention = graph._replay_attn_backend().full_attn_backend
            current["attention"] = record_attention(
                snapshots.attention[size], attention, self.model_runner.req_to_token_pool, batch,
                current["positions"], point, input_name,
            )
        return result

    @wraps(sample)
    def take_sample(verify_input, batch, logits_output, grammar_mask=None):
        result = sample(verify_input, batch, logits_output, grammar_mask)
        if current is None:
            return result
        assert grammar_mask is None and batch.sampling_info.is_all_greedy and verify_input.tree_topk == 1
        predict, lengths, indices = result
        indices, counts, predict = indices.tolist(), lengths.tolist(), predict.tolist()
        candidates = current["candidate_ids"]
        assert 1 <= min(counts) <= max(counts) <= 4
        current["sampling"] = []
        for row, (count, accepted) in enumerate(zip(counts, indices, strict=True)):
            assert accepted[:count] == list(range(row * 4, row * 4 + count))
            assert all(index == -1 for index in accepted[count:])
            accepted_ids = [predict[index] for index in accepted[:count]]
            assert accepted_ids[:-1] == candidates[row][1:count]
            assert all(predict[index] == current["logit_rows"][index]["top1"] for index in accepted[:count])
            if count < 4:
                assert accepted_ids[-1] != candidates[row][count]
            current["sampling"].append(dict(
                accepted_drafts=count - 1, accepted_rows=accepted[:count],
                first_rejected_draft=count if count < 4 else None, submitted_ids=accepted_ids,
                submission_sources=["draft"] * (count - 1) + ["bonus" if count == 4 else "correction"],
            ))
        return result

    @wraps(commit)
    def take_commit(target_worker, batch, accept_lens, accept_index, draft_token_num):
        if current is not None:
            assert "sampling" in current and "logit_rows" in current and draft_token_num == 4
        result = commit(target_worker, batch, accept_lens, accept_index, draft_token_num)
        if current is not None:
            current["native_commit_called"] = True
        return result

    @wraps(verify)
    def take_verify(self, batch, *args, **kwargs):
        nonlocal current, round_index, after_fork
        ids = [req.rid for req in batch.reqs]
        if not ids or not all(rid.startswith(REQUEST_PREFIX) for rid in ids):
            return verify(self, batch, *args, **kwargs)
        size = len(ids)
        positions = batch.spec_info.positions.reshape(size, 4).tolist()
        draft = batch.spec_info.draft_token.view(size, 4)
        native = draft.tolist()
        before = []
        for req, pos, row in zip(batch.reqs, positions, native, strict=True):
            outputs.setdefault(req.rid, [row[0]])
            assert pos == list(range(pos[0], pos[0] + 4))
            n = pos[0] - len(req.origin_input_ids) + 1
            assert n == len(outputs[req.rid]) and row[0] == outputs[req.rid][-1]
            before.append(n)
        assert [p[0] for p in positions] == batch.seq_lens.tolist()
        signatures = [prefix_hash([*req.origin_input_ids, *outputs[req.rid]]) for req in batch.reqs]
        point = None
        if round_index == 0:
            point = "first"
        if after_fork:
            point = "following"
            after_fork = False
        if before == anchor and size == expected_batch:
            point = "fork"
            after_fork = True
        if plan is not None and point == "fork":
            assert signatures == plan["prefix_sha256"] and positions == plan["positions"] and ids == plan["ids"]
            assert [row[0] for row in native] == [row[0] for row in plan["candidate_ids"]]
            draft.copy_(draft.new_tensor(plan["candidate_ids"]))
        runner = self.target_worker.model_runner
        req_pool = runner.req_to_token_pool
        slots = req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices)).tolist()
        current = dict(round=round_index, ids=ids, output_before=before, positions=positions, point=point,
                       native_candidates=native, candidate_ids=draft.tolist(), prefix_sha256=signatures)
        if point:
            current["state_before"] = replay_state(req_pool.mamba_pool, slots)
        result = verify(self, batch, *args, **kwargs)
        if point:
            current["state_after"] = replay_state(req_pool.mamba_pool, slots)
        assert current["native_commit_called"]
        for row, (rid, length) in enumerate(zip(ids, result.accept_lens.tolist(), strict=True)):
            ids_out = current["sampling"][row]["submitted_ids"]
            assert len(ids_out) == length and result.new_seq_lens[row].item() == positions[row][0] + length
            if point:
                old, new = current["state_before"][row], current["state_after"][row]
                write_pos = length if old["flush"] else old["write_pos"] + length
                cache_base = (old["cache_base"] + old["write_pos"]) % 16 if old["flush"] else old["cache_base"]
                assert (new["write_pos"], new["cache_base"], new["flush"]) == (
                    write_pos, cache_base, int(write_pos + 8 > 16))
            outputs[rid].extend(ids_out)
        if point:
            traced_points.add(point)
            torch.save(current, output / f"{point}.pt")
            print("GREEDY_FORK_PROBE", point, positions, current["sampling"], flush=True)
        compact = {key: value for key, value in current.items()
                   if key not in ("full_logits", "layer_outputs", "attention", "state_before", "state_after")}
        with (output / "verify.jsonl").open("a") as stream:
            stream.write(json.dumps(compact, allow_nan=False, separators=(",", ":")) + "\n")
        round_index += 1
        current = None
        return result

    @wraps(internal_state)
    def finish(self, *args, **kwargs):
        result = internal_state(self, *args, **kwargs)
        if outputs:
            write(output / "probe.json", dict(short_cap=cap, anchor=anchor, forced_plan=forced,
                                              rounds=round_index, traced_points=sorted(traced_points),
                                              observed_output=outputs))
        return result

    TpModelWorker.forward_batch_generation = forward
    EAGLEWorkerV2.verify = take_verify
    eagle_worker_common.eagle_sample = take_sample
    eagle_worker_common.commit_mamba_states_after_verify = take_commit
    Scheduler.get_internal_state = finish
