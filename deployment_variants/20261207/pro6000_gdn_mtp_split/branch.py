"""Branch at the real GDN MTP proposer, before its first KV write."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from hashlib import sha256
from inspect import signature


@contextmanager
def override_method(obj, name, value):
    had_instance_value = name in vars(obj)
    old = vars(obj).get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if had_instance_value:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


def clone_cad(cad):
    """Separate the metadata storage the proposal loop mutates in place."""
    configs = {"seq_lens": cad.seq_lens.clone(), "slot_mapping": cad.slot_mapping.clone()}
    if cad.seq_lens_cpu_upper_bound is not None:
        configs["seq_lens_cpu_upper_bound"] = cad.seq_lens_cpu_upper_bound.clone()
    return replace(cad, **configs)


def digest_bytes(tensor):
    import torch

    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class DraftCacheTransaction:
    """Snapshot only candidate write destinations, including rejected padding."""

    def __init__(self, proposer, arguments, positions):
        import torch

        [self.layer_name] = proposer._draft_attn_layer_names
        layer = proposer.vllm_config.compilation_config.static_forward_context[self.layer_name]
        self.cache = layer.kv_cache
        if self.cache.ndim != 4 or self.cache.shape[1] != 4 or self.cache.shape[-1] != 512:
            raise RuntimeError(f"Unexpected Qwen draft KV shape {self.cache.shape}")
        if self.cache.dtype != torch.bfloat16 or self.cache.shape[2] != proposer.block_size:
            raise RuntimeError("Draft transaction requires the deployed BF16 paged layout")
        self.block_size = proposer.block_size
        cad = arguments["common_attn_metadata"]
        following = positions[:, None] + torch.arange(1, 3, device=positions.device)
        if bool((following >= proposer.max_model_len).any()):
            raise RuntimeError("Draft transaction hit context-position clamping")
        table = cad.block_table_tensor
        next_pages = table.gather(1, torch.div(following, self.block_size, rounding_mode="floor").long())
        next_slots = next_pages.long() * self.block_size + following.remainder(self.block_size)
        first = cad.slot_mapping.long()
        logical = arguments["target_positions"]
        logical = logical if logical.ndim == 1 else logical[0]
        lengths = cad.query_start_loc[1:] - cad.query_start_loc[:-1]
        request_rows = torch.repeat_interleave(torch.arange(cad.num_reqs, device=positions.device),
                                                lengths, output_size=cad.num_actual_tokens)
        live = first >= 0
        history_slots = logical < positions[request_rows]
        if bool((live & history_slots).any()):
            raise RuntimeError("Branch stage zero would write a slot preceding the current MTP root")
        first_pages = table[request_rows, logical.clamp_min(0).div(self.block_size, rounding_mode="floor").long()]
        expected_first = first_pages.long() * self.block_size + logical.remainder(self.block_size)
        if bool((live & (first != expected_first)).any()):
            raise RuntimeError("Stage-zero physical write does not map to the target's logical position")
        slots = torch.cat((first, next_slots.flatten()))
        self.touched = torch.unique(slots[slots >= 0])
        self.pages = self.touched.div(self.block_size, rounding_mode="floor")
        self.offsets = self.touched.remainder(self.block_size)
        self.anchor = self.cache[self.pages, :, self.offsets, :].clone()
        self.expected = (first.tolist(), next_slots[:, 0].tolist(), next_slots[:, 1].tolist())
        if len(self.expected[0]) != cad.num_actual_tokens:
            raise RuntimeError("Stage-zero slot mapping does not cover all scheduled rows")

    def run(self, proposer, invoke):
        """Read the real dispatched write maps and restore the pre-call bytes."""
        import torch

        get_map = proposer._get_slot_mapping
        observed = []

        @wraps(get_map)
        def observe(*args, **kwargs):
            value = get_map(*args, **kwargs)
            slots = value[self.layer_name].tolist()
            if len(observed) >= len(self.expected):
                raise RuntimeError("Unexpected additional draft KV write stage")
            expected = self.expected[len(observed)]
            if slots[:len(expected)] != expected or any(slot >= 0 for slot in slots[len(expected):]):
                raise RuntimeError(f"Draft KV write map changed at stage {len(observed)}")
            observed.append(slots)
            return value

        try:
            with override_method(proposer, "_get_slot_mapping", observe):
                output = invoke().clone()
            if len(observed) != 3:
                raise RuntimeError(f"Expected three actual draft forwards, saw {len(observed)}")
        finally:
            self.cache[self.pages, :, self.offsets, :] = self.anchor
            restored = self.cache[self.pages, :, self.offsets, :]
            # Compare BF16 bit patterns, including unused slots with any NaN payload.
            if not torch.equal(restored.view(torch.int16), self.anchor.view(torch.int16)):
                raise RuntimeError("Draft rollback did not restore the original write slots")
        return output


class BranchProbe:
    """Record native h or run interventions on the currently live draft history.

    resolve binds physical request rows to the canonical (prompt, generated
    prefix length) key of the token sampled just before this proposer call.
    reference contains CPU BF16 vectors, or records with h, position, next_token
    and target_token fields from the other precision's native tape.
    """

    def __init__(self, resolve, reference=None, selection=None, *, common=False):
        self.resolve = resolve
        self.reference = reference
        self.selection = selection
        self.common = common
        self.hidden = {}
        self.inputs = {}
        self.sequences = {}
        self.skipped = []
        self.stats = Counter()
        self.last_transaction = None

    def _record(self, tag, rows, drafts):
        for key, proposal in zip(rows, drafts.tolist()):
            if key is None:
                continue
            name = (tag, *key)
            if name in self.sequences:
                raise RuntimeError(f"Duplicate actual MTP proposal {name}")
            self.sequences[name] = proposal

    def propose(self, runner, drafter, original, *args, **kwargs):
        import torch

        bound = signature(original).bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if drafter.method != "mtp" or a["num_speculative_tokens"] != 3:
            return original(*args, **kwargs)
        if (drafter.parallel_drafting or drafter.constant_draft_positions or
                drafter.needs_extra_input_slots or not drafter.pass_hidden_states_to_model or
                self.common and self.selection is None):
            raise RuntimeError("This branch hook only supports sequential three-step Qwen MTP")
        if not a["sampling_metadata"].all_greedy or a["mm_embed_inputs"] is not None:
            raise RuntimeError("MTP branch requires deterministic text-only greedy decoding")
        cad = a["common_attn_metadata"]
        take = a["token_indices_to_sample"]
        if take is None:
            take = cad.query_start_loc[1:] - 1
        positions = a["target_positions"]
        positions = positions[take] if positions.ndim == 1 else positions[:, take]
        if positions.ndim == 2:
            if not bool((positions == positions[:1]).all()):
                raise RuntimeError("Text-only Qwen positions diverged across RoPE axes")
            positions = positions[0]
        pos_cpu = positions.tolist()
        next_cpu = a["next_token_ids"].tolist()
        keys = self.resolve(runner, next_cpu, pos_cpu)
        if len(keys) != cad.num_reqs:
            raise RuntimeError("The prefix resolver did not bind each MTP request row")
        if not any(key is not None for key in keys):
            return original(*args, **kwargs)
        source_h = a["target_hidden_states"]
        if source_h.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected MTP h dtype {source_h.dtype}")
        native_vectors = source_h[take].cpu()
        current_tokens = a["target_token_ids"][take].tolist()
        probe_vectors = []
        probe_rows = []
        for row, key in enumerate(keys):
            if key is None:
                continue
            if key in self.inputs:
                raise RuntimeError(f"Repeated MTP primary input {key}")
            native = native_vectors[row].clone()
            record = dict(position=pos_cpu[row], target_token=current_tokens[row], next_token=next_cpu[row])
            self.inputs[key] = dict(record, hidden_sha256=digest_bytes(native))
            self.hidden[key] = native
            if self.reference is None:
                continue
            if key not in self.reference:
                self.skipped.append(dict(key=key, reason="missing opposite h"))
                continue
            alternative = self.reference[key]
            if isinstance(alternative, dict):
                if any(alternative[field] != actual for field, actual in record.items()):
                    raise RuntimeError(f"Opposite MTP h had different token or position at {key}")
                alternative = alternative["h"]
            if alternative.shape != native.shape or alternative.dtype != native.dtype:
                raise RuntimeError(f"Opposite MTP h had different representation at {key}")
            probe_vectors.append(alternative)
            probe_rows.append(row)

        def branch_scope(tag, common=False):
            if self.selection is None:
                return nullcontext()
            return self.selection.branch(tag, common=common, prefixes=keys)

        if probe_rows:
            tx = DraftCacheTransaction(drafter, a, positions)
            row_index = torch.tensor(probe_rows, device=take.device, dtype=torch.long)
            alternate = source_h.clone()
            alternate.index_copy_(0, take[row_index].long(), torch.stack(probe_vectors).to(source_h.device))
            eligible = set(probe_rows)
            selected_keys = [key if row in eligible else None for row, key in enumerate(keys)]
            lengths = (cad.seq_lens if a["num_rejected_tokens_gpu"] is None else
                       cad.seq_lens - a["num_rejected_tokens_gpu"])
            common_allowed = self.common and self.selection.has_reference(
                runner.input_batch.req_ids[:cad.num_reqs], lengths.tolist())
            for tag, matrix, use_common in (("swap", alternate, False),
                                             ("common_native", source_h, True),
                                             ("common_swap", alternate, True)):
                if use_common and not common_allowed:
                    continue
                alternative_args = dict(a, target_hidden_states=matrix,
                                        common_attn_metadata=clone_cad(cad))
                # A counterfactual also replays the model graphs, but those
                # replays are not part of the native engine path's receipt.
                with (branch_scope(tag, use_common),
                      override_method(torch.cuda.CUDAGraph, "replay", self.graph_replay)):
                    result = tx.run(drafter, lambda: original(**alternative_args))
                self._record(tag, selected_keys, result)
                self.stats[tag] += len(probe_rows)
                self.stats["restored_transactions"] += 1
            self.last_transaction = dict(requests=len(keys), write_slots=int(tx.touched.numel()),
                                         slot_map_stage_lengths=[len(x) for x in tx.expected],
                                         actual_write_maps_verified=True, restore_exact=True,
                                         writes_current_root_or_later=True)

        with branch_scope("native"):
            native = original(*args, **kwargs)
        self._record("native", keys, native)
        self.stats["native"] += sum(key is not None for key in keys)
        return native

    def install(self):
        import torch
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        self.graph_replay = torch.cuda.CUDAGraph.replay
        native = GPUModelRunner.propose_draft_token_ids

        @wraps(native)
        def run(runner, *args, **kwargs):
            drafter = runner.drafter
            original = drafter.propose

            @wraps(original)
            def instrument(*pos, **kw):
                return self.propose(runner, drafter, original, *pos, **kw)

            with override_method(drafter, "propose", instrument):
                return native(runner, *args, **kwargs)

        GPUModelRunner.propose_draft_token_ids = run
        return self

    def tape(self):
        return {key: dict(self.inputs[key], h=value) for key, value in self.hidden.items()}

    def proof(self):
        return dict(counts=dict(self.stats), last_transaction=self.last_transaction,
                    skipped=self.skipped,
                    injected_factors=["target_hidden_states at accepted MTP root only"],
                    stable_factors=["target_token_id", "next_token_id", "logical_position",
                                    "persistent historical KV bytes", "proposal rule"])
