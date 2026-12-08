"""Trace or align the logical history actually read by the GDN F2048 draft."""

from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent.parent
FULL_BUDGET = 2048
REMOTE = 1024
STAGES = 3
KV_HEADS = 4


def _digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().astype("<i4", copy=False).tobytes()).hexdigest()


def load_reference(path, branch="native"):
    """Read a native selector tape and retain its lossless per-head indexing."""
    payload = json.loads(Path(path).read_bytes())
    if payload["budget"] != FULL_BUDGET or payload["kv_heads"] != KV_HEADS:
        raise ValueError("Unexpected target-guided draft layout")
    entries = {(row["request_id"], row["history_tokens"]): row
               for row in payload["records"] if row["branch"] == branch}
    if len(entries) != sum(row["branch"] == branch for row in payload["records"]):
        raise ValueError("Duplicate common-selector reference")
    return entries, payload["ordered_remote_positions"]


class SelectionProbe:
    """Trace selector reads; common branches borrow logical indices, never KV."""

    def __init__(self, canonicalize, reference=None):
        self.canonicalize = canonicalize
        self.reference, self.reference_picks = (reference if reference is not None else ({}, {}))
        self.records = {}
        self.picks = {}
        self.refresh = {}
        self._scope = {"label": "native", "common": False}
        self._reference_tensors = {}
        self._native_ids = {}

    def has_reference(self, request_ids, lengths):
        return all((self.canonicalize(rid), length) in self.reference
                   for rid, length in zip(request_ids, lengths, strict=True))

    @contextmanager
    def branch(self, label, common=False, prefixes=None):
        previous = self._scope
        scope = {"label": label, "common": bool(common),
                 "prefixes": {} if prefixes is None else dict(x for x in prefixes if x is not None)}
        self._scope = scope
        try:
            yield
        finally:
            try:
                restore = scope.get("restore")
                if restore is not None:
                    restore()
            finally:
                self._scope = previous

    def _preserve_native_counters(self, state):
        if self._scope["label"] == "native" or "restore" in self._scope:
            return
        replay = state.graph_replays[:]
        dispatch = state.dispatch.copy()
        decode = state.decode_reads[:]
        budget = [v.clone() if v is not None else None for v in state.history_budget_reads]
        fast = [getattr(state, name, None)
                for name in ("fast_read_counts", "fast_budget_counts")]
        fast_values = [v.clone() if v is not None else None for v in fast]
        last_read = state.last_read
        eager = state.dense_decode_reads, state.prefill_reads

        def restore():
            state.graph_replays[:] = replay
            state.dispatch.clear()
            state.dispatch.update(dispatch)
            state.decode_reads[:] = decode
            for index, value in enumerate(budget):
                if value is None:
                    state.history_budget_reads[index] = None
                else:
                    state.history_budget_reads[index].copy_(value)
            for name, value in zip(("fast_read_counts", "fast_budget_counts"), fast_values, strict=True):
                target = getattr(state, name, None)
                if target is not None:
                    if value is None:
                        target.zero_()
                    else:
                        target.copy_(value)
            state.last_read = last_read
            state.dense_decode_reads, state.prefill_reads = eager

        self._scope["restore"] = restore

    def _note_refresh(self, state, before):
        for index, raw in enumerate(state.requests):
            after = state.remote.get(raw)
            if after is not None and before.get(raw) is not after:
                if state.prefilling[index]:
                    raise RuntimeError("Target refresh unexpectedly occurred inside draft prefill")
                self.refresh[raw] = {
                    "history_tokens": int(state.accepted_lengths[index].item()),
                    "source": "target",
                }

    def _reference_values(self, state, remote, lengths):
        import torch

        entries = [self.reference[self.canonicalize(rid), h]
                   for rid, h in zip(state.requests, lengths, strict=True)]
        values = []
        for record in entries:
            digest = record["old_sha256"]
            identifier = digest, remote.device
            if identifier not in self._reference_tensors:
                raw = self.reference_picks[digest]
                content = torch.tensor(raw, device=remote.device, dtype=remote.dtype)
                if content.shape != (KV_HEADS, REMOTE) or _digest(content) != digest:
                    raise ValueError(f"Malformed common-selector remote positions {digest}")
                self._reference_tensors[identifier] = content
            values.append(self._reference_tensors[identifier])
        return entries, torch.stack(values)

    def _observe(self, state, logical, remote, history, lengths, reference_entries, read_path):
        import torch

        actual = logical[..., :FULL_BUDGET].detach().cpu().to(torch.int32)
        old = remote.detach().cpu().to(torch.int32)
        history = history.detach().cpu().reshape(-1, 1, 1)
        recent = history - REMOTE + torch.arange(REMOTE, dtype=history.dtype).reshape(1, 1, -1)
        expected = torch.cat((old, recent.expand(-1, KV_HEADS, -1).to(torch.int32)), dim=-1)
        if not torch.equal(actual, expected):
            raise RuntimeError("Indexed F draft did not use the declared logical positions")
        if not bool(((old >= 0) & (old < history - REMOTE)).all()):
            raise RuntimeError("Remote positions overlap the recent suffix or are outside the history")
        if not bool((old[..., 1:] > old[..., :-1]).all()):
            raise RuntimeError("Remote positions are not strictly ordered")
        for index, (raw, length) in enumerate(zip(state.requests, lengths, strict=True)):
            case = self.canonicalize(raw)
            pointer = state.remote[raw]
            native = self._native_ids.get(raw)
            if native is None or native[0] is not pointer:
                self._native_ids[raw] = pointer, _digest(pointer)
            native_refresh = self.refresh.get(raw, {
                "history_tokens": int(state.prompts[index]),
                "source": "draft_prefill",
            })
            applied_refresh = (reference_entries[index]["applied_latest_refresh"]
                               if reference_entries is not None else native_refresh)
            old_sha = _digest(old[index])
            pos_sha = _digest(actual[index])
            if old_sha not in self.picks:
                self.picks[old_sha] = old[index].tolist()
            if reference_entries is not None and pos_sha != reference_entries[index]["positions_sha256"]:
                raise RuntimeError("Common-selector branch changed ordered logical read positions")
            record = {
                "request_id": case,
                "history_tokens": length,
                "branch": self._scope["label"],
                "common": self._scope["common"],
                "positions_sha256": pos_sha,
                "old_sha256": old_sha,
                "native_old_sha256": self._native_ids[raw][1],
                "recent_start": length - REMOTE,
                "read_path": read_path,
                "applied_latest_refresh": applied_refresh,
                "native_latest_refresh": native_refresh,
            }
            if case in self._scope.get("prefixes", {}):
                generated = self._scope["prefixes"][case]
                if length != int(state.prompts[index]) + generated - 1:
                    raise RuntimeError(f"Unaligned F selector read for {case} prefix {generated}")
                record["generated_prefix"] = generated
            key = self._scope["label"], case, length
            if key in self.records and self.records[key] != record:
                raise RuntimeError(f"Selector changed within post-acceptance prefix {key}")
            self.records[key] = record

    def install(self):
        """Observe the actual indexed F reads in the graph and eager fallback."""
        for name in ("pro6000_vllm_lq_fast_f", "pro6000_vllm_lq"):
            directory = str(ROOT / name)
            if directory not in sys.path:
                sys.path.insert(1, directory)
        import rift_vllm
        from fast_rift import FastTargetGuided

        start = FastTargetGuided.start
        execute = FastTargetGuided.execute
        fallback = rift_vllm.TargetGuided.sparse

        @wraps(start)
        def start_probe(state, bound):
            self._preserve_native_counters(state)
            before = dict(state.remote)
            result = start(state, bound)
            self._note_refresh(state, before)
            if self._scope["label"] != "native" and any(state.prefilling):
                raise RuntimeError("Mixed-source drafting requires a committed post-prefill prefix")
            return result

        @wraps(execute)
        def execute_probe(state, native_forward, kwargs, step, shape):
            import torch

            buffers, bound_step = state.active_buffers
            if bound_step != step or step not in range(STAGES):
                raise RuntimeError("Unexpected F draft stage")
            if torch.cuda.is_current_stream_capturing():
                return execute(state, native_forward, kwargs, step, shape)
            lengths = buffers.history.tolist()
            if any(h < FULL_BUDGET for h in lengths):
                raise RuntimeError("F diagnostic requires at least 2048 positions per request")
            entries, backup = None, None
            if self._scope["common"]:
                entries, override = self._reference_values(state, buffers.remote, lengths)
                backup = buffers.remote.clone()
                buffers.remote.copy_(override)
            try:
                result = execute(state, native_forward, kwargs, step, shape)
                if step == 0:
                    self._observe(state, buffers.logical, buffers.remote, buffers.history, lengths,
                                  entries, "fast_indexed")
                return result
            finally:
                if backup is not None:
                    buffers.remote.copy_(backup)

        @wraps(fallback)
        def fallback_probe(state, layer, query, keys, values, metadata):
            import torch

            if state.stage is None or not state.is_draft(layer) or any(state.prefilling):
                return fallback(state, layer, query, keys, values, metadata)
            cad, step = state.stage
            if step not in range(STAGES):
                raise RuntimeError("Unexpected eager F draft stage")
            if step != 0 and not self._scope["common"]:
                return fallback(state, layer, query, keys, values, metadata)
            history = state.accepted_lengths
            lengths = history.tolist()
            if any(h <= FULL_BUDGET for h in lengths):
                raise RuntimeError("Eager F evidence requires a long committed history")
            native = state.remote
            remote = torch.stack([native[rid] for rid in state.requests])
            entries = None
            if self._scope["common"]:
                entries, remote = self._reference_values(state, remote, lengths)
                state.remote = {**native, **dict(zip(state.requests, remote, strict=True))}
            indexed = rift_vllm.indexed_attention
            observed = []

            @wraps(indexed)
            def observe_indexed(q, k, v, logical, physical, *args, **kwargs):
                result = indexed(q, k, v, logical, physical, *args, **kwargs)
                if not torch.equal(physical, rift_vllm.paged_slots(cad.block_table_tensor, logical, k.shape[1])):
                    raise RuntimeError("Eager F used a mismatched physical page mapping")
                observed.append(logical)
                return result

            if step == 0:
                rift_vllm.indexed_attention = observe_indexed
            try:
                result = fallback(state, layer, query, keys, values, metadata)
            finally:
                rift_vllm.indexed_attention = indexed
                state.remote = native
            if step == 0:
                if len(observed) != 1:
                    raise RuntimeError("Expected one actual eager F stage-zero indexed read")
                self._observe(state, observed[0], remote, history, lengths, entries, "eager_indexed")
            return result

        FastTargetGuided.start = start_probe
        FastTargetGuided.execute = execute_probe
        rift_vllm.TargetGuided.sparse = fallback_probe

    def save(self, path):
        with Path(path).open("x") as file:
            json.dump({
                "budget": FULL_BUDGET,
                "kv_heads": KV_HEADS,
                "layout": "ascending selected remote positions then ascending recent positions for each KV head",
                "hash": "SHA-256 of contiguous little-endian int32 [KV head, historical position]",
                "records": [self.records[key] for key in sorted(self.records)],
                "ordered_remote_positions": self.picks,
            }, file, separators=(",", ":"), allow_nan=False)
            file.write("\n")
