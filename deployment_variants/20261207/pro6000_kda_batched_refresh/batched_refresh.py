"""Wire the asynchronous batch selector into the qualified sampled draft path."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

from batch_rank import BatchRank
import fast_rift
from ranking import rank_remote as serial_rank
import rift_vllm
from rift_indices import BUDGET, REFRESH_INTERVAL, REMOTE, accepted_target_rows, next_refresh_length


class Cohort:
    def __init__(self, state):
        self.ids = tuple(state.requests)
        current = torch.stack([state.remote[rid] for rid in self.ids])
        self.host_floor = np.array([state.due[rid] for rid in self.ids], dtype=np.int64)
        due = torch.tensor(self.host_floor, device=current.device, dtype=torch.int32)
        self.rank = BatchRank(current, due, state.runner.model_config.max_model_len)
        self.generation = 0
        self.host_checks = 0
        self.skips = 0
        self.warm = False
        for i, rid in enumerate(self.ids):
            state.remote[rid] = self.rank.selected[i]

    def counts(self):
        return self.rank.stats.tolist()

    def last_update(self, state, count):
        if count == 0:
            return None
        history = self.rank.last_history.item()
        return dict(history=history, query_position=history-1, source="target", selected=REMOTE,
                    target_layer=state.target.layer_name)


@contextmanager
def install(*, shadow=False):
    base_start = rift_vllm.TargetGuided.start
    draft_forward = fast_rift.FastTargetGuided.forward
    buffers_update = fast_rift.DraftBuffers.update
    base_receipt = fast_rift.FastTargetGuided.receipt
    prefill_rank = rift_vllm.rank_remote
    active = None
    audit = dict(initial_calls=0, mixed_serial_calls=0, rebinds=0, sampled=0, checked_bounds=0,
                 verified=[], mismatches=[])

    def legacy_rank(q, p, cache, table, history, scale):
        if q.shape[0] == 64:
            audit["initial_calls"] += 1
            return prefill_rank(q, p, cache, table, history, scale)
        audit["mixed_serial_calls"] += 1
        return serial_rank(q, p, cache, table, history, scale)

    def retire(state, prev):
        # Cohort membership changes are outside the fixed-batch timed path.
        # Preserve the latest device selection and cadence for surviving IDs.
        count = prev.counts()[0]
        for rid, due in zip(prev.ids, prev.rank.due.tolist()):
            if rid in state.remote:
                state.due[rid] = due
        if count:
            state.refreshes += count
            state.last_refresh = prev.last_update(state, count)
            state.last_refresh_indices = prev.rank.last_indices.view(1, REMOTE)
        state.batched_refresh_cohort = None
        audit["rebinds"] += 1

    def verify(before_due, before, history, cohort, queries, positions, cache, table, state):
        due = [row for row, (h, visit) in enumerate(zip(history, before_due)) if h >= visit and h > BUDGET]
        actual = cohort.rank.count.item()
        selected = cohort.rank.active[:actual].tolist()
        assert selected == due, (selected, due)
        visits = cohort.rank.due.tolist()
        for row in range(len(history)):
            if row in due:
                q = rift_vllm._absorbed(queries[row:row+1], state.target)
                expected = serial_rank(q, positions[row:row+1], cache, table[row], history[row], state.target.impl.scale)
                got = cohort.rank.selected[row]
                if not torch.equal(expected, got):
                    difference = dict(row=row, history=history[row], different_positions=int((expected != got).sum()),
                                      expected_blocks=(expected.flatten()//128).unique().tolist(),
                                      actual_blocks=(got.flatten()//128).unique().tolist())
                    audit["mismatches"].append(difference)
                    raise AssertionError(difference)
                assert visits[row] == next_refresh_length(history[row], before_due[row])
                audit["sampled"] += 1
            else:
                assert visits[row] == before_due[row] and torch.equal(before[row], cohort.rank.selected[row])
        if due:
            audit["verified"].append(dict(rows=due, histories=[history[i] for i in due]))

    def start(state, bound):
        rejected = bound["num_rejected_tokens_gpu"]
        if state.model != "kda" or rejected is None:
            return base_start(state, bound)
        # Reuse the frozen proposer metadata preparation without the serial
        # refresh and its device-to-host accepted-length synchronisation.
        base_start(state, dict(bound, num_rejected_tokens_gpu=None))
        cad = bound["common_attn_metadata"]
        upper = cad.seq_lens_cpu_upper_bound
        prev = getattr(state, "batched_refresh_cohort", None)
        feasible = (state.requests and not any(state.prefilling)
                    and all(rid in state.remote for rid in state.requests)
                    and upper is not None and cad.max_query_len <= 4
                    and not state.runner.use_async_scheduling and bound["num_speculative_tokens"] == 3)
        if prev is not None and (not feasible or prev.ids != tuple(state.requests)):
            retire(state, prev)
            prev = None
        if not feasible:
            return base_start(state, bound)
        state.accepted_lengths = cad.seq_lens - rejected
        if prev is None:
            prev = Cohort(state)
            state.batched_refresh_cohort = prev
        cap = upper[:len(state.requests)].numpy()
        prev.host_checks += 1
        possible = np.any(cap >= prev.host_floor)
        if shadow:
            history = state.accepted_lengths.tolist()
            assert all(int(top) - 3 <= length <= int(top) for top, length in zip(cap, history))
            audit["checked_bounds"] += len(history)
            before_due = prev.rank.due.tolist()
            if not possible:
                assert all(length < due for length, due in zip(history, before_due))
        if not possible and prev.warm:
            prev.skips += 1
            return

        assert state.target_queries is not None and bound["token_indices_to_sample"] is not None
        queries, positions, lengths = accepted_target_rows(
            state.target_queries, rift_vllm._positions(bound["target_positions"]),
            bound["token_indices_to_sample"], cad.query_start_loc, cad.seq_lens, rejected)
        keys, _ = rift_vllm._mla_cache(state.target)
        table = state.target_table(state.requests)
        signal = rift_vllm._absorbed(queries, state.target)
        if not prev.warm:
            # Load compiled kernels for the real strides before any timed
            # refresh. A zero-length queue cannot change due or selection.
            prev.rank.refresh(signal, keys, table, torch.zeros_like(lengths), state.target.impl.scale)
            prev.warm = True
        if not possible:
            prev.skips += 1
            return
        if shadow:
            before = prev.rank.selected.clone()
        prev.rank.refresh(signal, keys, table, lengths, state.target.impl.scale)
        prev.generation += 1
        # On the synchronous four-position runner, no more than three rows
        # of the scheduled position range are rejected. The host threshold
        # is a conservative floor. Only the GPU updates the exact cadence.
        lower = cap.astype(np.int64) - 3
        prev.host_floor += np.maximum((lower - prev.host_floor) // REFRESH_INTERVAL + 1, 0) * REFRESH_INTERVAL
        if shadow:
            verify(before_due, before, history, prev, queries, positions, keys, table, state)
            assert all(floor <= due for floor, due in zip(prev.host_floor, prev.rank.due.tolist()))

    def forward(state, call, pos, kw):
        nonlocal active
        active = getattr(state, "batched_refresh_cohort", None)
        try:
            return draft_forward(state, call, pos, kw)
        finally:
            active = None

    def update(buffers, metadata, lengths, remote, request_ids):
        if active is None or tuple(request_ids) != active.ids:
            return buffers_update(buffers, metadata, lengths, remote, request_ids)
        buffers.table.copy_(metadata.block_table_tensor)
        buffers.history.copy_(lengths)
        version = active, active.generation
        if getattr(buffers, "_batched_generation", None) != version or buffers.selection is not None:
            buffers.remote.copy_(active.rank.selected)
            buffers._batched_generation = version
            buffers.selection = None

    def receipt(state):
        original = base_receipt(state)
        cohort = getattr(state, "batched_refresh_cohort", None)
        if cohort is None:
            return original
        count, launches, occupied, max_due = cohort.counts()
        original["refreshes"] += count
        if count:
            last = cohort.rank.last_indices.cpu().contiguous()
            original["last_refresh"] = dict(cohort.last_update(state, count), selected_shape=[1, REMOTE],
                                            selected_sha256=sha256(last.numpy().tobytes()).hexdigest(),
                                            selected_min=int(last.min()), selected_max=int(last.max()))
        original["batched_refresh"] = dict(refreshes=count, launches=launches, nonempty_launches=occupied,
                                            max_due=max_due, host_checks=cohort.host_checks,
                                            host_skips=cohort.skips, warmed=cohort.warm,
                                            sync_path_rebinds=audit["rebinds"],
                                            checked_device_bounds=audit["checked_bounds"], shadow_exact=audit["sampled"])
        return original

    with ExitStack() as stack:
        for typ, methods in ((rift_vllm.TargetGuided, {"start": start}),
                             (fast_rift.FastTargetGuided, {"forward": forward, "receipt": receipt}),
                             (fast_rift.DraftBuffers, {"update": update}),
                             (rift_vllm, {"rank_remote": legacy_rank})):
            for name, fn in methods.items():
                stack.enter_context(patch.object(typ, name, fn))
        yield audit
