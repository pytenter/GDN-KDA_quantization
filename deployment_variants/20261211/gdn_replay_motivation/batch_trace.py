"""Inspect early full-batch verifier logits on matched GSM8K requests."""

from array import array
from hashlib import sha256
import json
import os
from pathlib import Path

import torch


def install():
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    root = Path(os.environ["MOTIVATION_TRACE"])
    reference = os.environ.get("MOTIVATION_REFERENCE")
    expected = json.loads(Path(reference).read_text().splitlines()[0]) if reference else None
    frame = None
    count = 0
    native_model = TpModelWorker.forward_batch_generation
    native_verify = EAGLEWorkerV2.verify

    def model(self, *args, **kwargs):
        output = native_model(self, *args, **kwargs)
        if frame is not None and kwargs.get("is_verify"):
            scores, ids = output.logits_output.next_token_logits.float().topk(4)
            frame["top_logits"] = {"token_ids": ids.tolist(), "values": scores.tolist()}
        return output

    def verify(self, batch, *args, **kwargs):
        nonlocal frame, count
        if count >= 3 or not (root/"trace.on").is_file() or batch.forward_mode.is_idle():
            return native_verify(self, batch, *args, **kwargs)
        proposed = batch.spec_info.draft_token.reshape(-1,4)
        positions = batch.spec_info.positions.reshape(-1,4).tolist()
        prompts = [sha256(array("I",req.origin_input_ids).tobytes()).hexdigest() for req in batch.reqs]
        frame = dict(round=count, actual_batch=len(prompts), input_hashes=prompts,
                     candidate_ids=proposed.tolist(), positions=positions)
        if count == 0:
            if expected is not None:
                by_input = dict(zip(expected["input_hashes"],expected["candidate_ids"]))
                candidates = [by_input[hash_] for hash_ in prompts]
                assert all(x[0]==y[0] for x,y in zip(candidates,frame["candidate_ids"]))
                proposed.copy_(proposed.new_tensor(candidates))
                frame["candidate_ids"] = candidates
            runner = self.target_worker.model_runner
            pool = runner.req_to_token_pool
            slots = pool.get_mamba_indices(batch.req_pool_indices).tolist()
            state = pool.mamba_pool.mamba_cache.temporal
            slot = slots[8]
            frame["checkpoint_prompt_hash"] = prompts[8]
            frame["checkpoint_sha256"] = sha256(state[:,slot].cpu().contiguous().numpy().tobytes()).hexdigest()
        output = native_verify(self,batch,*args,**kwargs)
        frame["accepted"] = output.accept_lens.tolist()
        frame["cuda_graph"] = bool(output.can_run_cuda_graph)
        with (root/"verifier.jsonl").open("a") as stream:
            stream.write(json.dumps(frame,allow_nan=False,separators=(",",":"))+"\n")
        count += 1
        frame = None
        return output

    TpModelWorker.forward_batch_generation = model
    EAGLEWorkerV2.verify = verify
