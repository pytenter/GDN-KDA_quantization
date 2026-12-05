"""Isolated early-prefill bypass for the single-layer Ling NEXTN draft."""

from hashlib import sha256
from pathlib import Path


def persist_kv_only(selector, backend, args, layer, batch, pre, count):
    # TritonAttnBackend.forward_extend has already performed the native KV
    # store before entering _forward_extend_unified. Only its output is unused.
    assert backend.is_draft_runner and backend.enable_deterministic and backend.page_size == 1
    assert batch.batch_size == 1 and batch.forward_mode.is_extend()
    assert not batch.forward_mode.is_draft_extend_v2()
    assert layer.layer_id == 0 and layer.qk_head_dim == 576
    assert args[1].shape[0] == count and batch.out_cache_loc.numel() == count
    assert 0 <= pre < 4 * 8192 and pre % 8192 == 0 and count == 8192
    assert selector.refresh_count == 0
    selector.kvonly_chunks += 1
    # Keep a finite shape-valid value for the original draft worker. The
    # scheduler discards this chunk's provisional predictor before decode.
    return args[1].zero_()


def install_audit(output, enabled):
    import torch
    from run_speed import dump
    from sparse import Selection
    from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    pointer = output / "current-unit"
    tracker = None

    def unit():
        if not pointer.is_file():
            return None
        path = Path(pointer.read_text().strip())
        return path if len(path.name) == 32 else None

    def fingerprint(tensor):
        bytes_view = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        return sha256(bytes_view.tobytes()).hexdigest()

    def values(tensor):
        return tensor.detach().reshape(-1).tolist()

    dispatch = Selection.dispatch

    def inspect_prefill(selector, fn, backend, args, kwargs, q, layer, batch, path):
        nonlocal tracker
        folder = unit() if path == "prefill" else None
        if folder is None:
            return dispatch(selector,fn,backend,args,kwargs,q,layer,batch,path)
        pre = batch.extend_prefix_lens_cpu[0]
        count = batch.extend_seq_lens_cpu[0]
        expected = int((folder / "prompt-length.txt").read_text())
        final = pre + count == expected
        if pre == 0:
            tracker = dict(path=folder, chunks=[])
        assert tracker is not None and tracker["path"] == folder
        assert pre == sum(row["positions"] for row in tracker["chunks"])

        pool = backend.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        assert k_buffer.shape[1:] == (1,576) and k_buffer.dtype == torch.bfloat16
        assert v_buffer.shape[1:] == (1,512) and v_buffer.dtype == torch.bfloat16
        assert k_buffer.data_ptr() == v_buffer.data_ptr()
        slots = backend.forward_metadata.out_cache_loc_full_physical
        if slots is None:
            slots = batch.out_cache_loc
        assert slots.numel() == count and slots.unique().numel() == count
        rows = k_buffer.index_select(0,slots.long())
        assert torch.isfinite(rows).all().item()
        record = dict(start=pre, positions=count, final=final, latent_sha256=fingerprint(rows[..., :512]),
                      rope_sha256=fingerprint(rows[..., 512:]), kv_dtype="bfloat16")
        before = selector.kvonly_chunks
        native_calls = []

        def observed_native(*a, **kw):
            native_calls.append(a[1].shape[0])
            return fn(*a,**kw)

        result = dispatch(selector,observed_native,backend,args,kwargs,q,layer,batch,path)
        used = selector.kvonly_chunks - before
        record.update(kv_only=bool(used), native_attention_query_rows=native_calls)
        assert used == int(enabled and not final)
        if final:
            assert selector.refresh_count == 1
            assert native_calls == [1]
            assert selector.old.numel() == 2048
            tracker["initial_rift"] = dict(old_positions_sha256=fingerprint(selector.old),
                final_64_query_sha256=fingerprint(q[-64:]), refresher=selector.refreshed,
                next_due=selector.next_refresh, selected_budget=4096)
        else:
            assert selector.refresh_count == 0
            assert native_calls == ([] if enabled else [count])
        tracker["chunks"].append(record)
        return result

    Selection.dispatch = inspect_prefill
    verify = EAGLEWorkerV2.verify

    def first_proposal(worker, batch, *args, **kwargs):
        folder = unit()
        if folder is None or tracker is None or tracker["path"] != folder or "verify" in tracker:
            return verify(worker,batch,*args,**kwargs)
        assert len(tracker["chunks"]) == 5 and tracker["chunks"][-1]["final"]
        assert len(batch.reqs) == 1 and worker.topk == 1 and worker.speculative_num_steps == 3
        candidates = values(batch.spec_info.draft_token)
        assert len(candidates) == 4
        result = verify(worker,batch,*args,**kwargs)
        accepted = int(result.accept_lens.item())
        assert result.can_run_cuda_graph and 1 <= accepted <= 4
        tracker["verify"] = dict(candidate_ids=candidates, committed_ids=values(result.next_token_ids)[:accepted],
                                 accepted_drafts=accepted-1, target_verify_graph=True)
        return result

    EAGLEWorkerV2.verify = first_proposal
    resolve = SchedulerBatchResultProcessor._resolve_spec_v2_tokens

    def first_resolved(processor, result, batch):
        output_ids = resolve(processor,result,batch)
        folder = unit()
        if folder is None or tracker is None or tracker["path"] != folder or "verified_cpu" in tracker:
            return output_ids
        first = tracker["verify"]
        assert len(batch.reqs[0].output_ids) == 1 and len(output_ids) == 1
        assert first["candidate_ids"][0] == batch.reqs[0].output_ids[0]
        assert output_ids[0] == first["committed_ids"]
        assert result.num_correct_drafts_per_req_cpu == [first["accepted_drafts"]]
        tracker["verified_cpu"] = True
        dump(folder / "kvonly-audit.json", {key:value for key,value in tracker.items() if key != "path"})
        return output_ids

    SchedulerBatchResultProcessor._resolve_spec_v2_tokens = first_resolved
