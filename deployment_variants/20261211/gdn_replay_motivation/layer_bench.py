"""Replay real first-layer Qwen inputs through the two production GDN kernels."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch
from sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_spec,
    gdn_replayssm_spec_decode,
)
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import fused_mamba_state_scatter_with_mask
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

from runner import write

BATCH = 32
VERIFY = 4
WINDOW = 16


class Trajectory:
    def __init__(self, folder, engine):
        rows = [torch.load(p, weights_only=True) for p in sorted(folder.glob("round-*.pt"))]
        assert rows and any(row["accepted"] < VERIFY for row in rows)
        self.verify_kernel = TritonGDNKernel()
        self.engine = engine
        self.inputs = []
        self.flushes = []
        write_position = 0
        flush = False
        for i, row in enumerate(rows):
            case = row["layer"]
            assert len(row["candidate_ids"]) == VERIFY and case["q"].shape[0] == VERIFY
            assert row["round"] == i and row["paths"] == {"snapshot": 24}
            payload = {key: case[key].cuda().repeat((BATCH,) + (1,) * (case[key].ndim-1)).contiguous()
                       for key in ("q","k","v","a","b")}
            payload["a_log"] = case["A_log"].cuda()
            payload["dt_bias"] = case["dt_bias"].cuda()
            payload["accepted"] = torch.full((BATCH,), row["accepted"], device="cuda", dtype=torch.int32)
            payload["last"] = payload["accepted"] - 1
            self.inputs.append(payload)
            self.flushes.append(flush)
            write_position = row["accepted"] if flush else write_position + row["accepted"]
            flush = write_position + 2*VERIFY > WINDOW
        self.initial = rows[0]["layer"]["initial"].cuda().repeat(BATCH,1,1,1).contiguous()
        self.state = torch.empty_like(self.initial)
        device = dict(device="cuda", dtype=torch.int32)
        self.slots = torch.arange(BATCH, **device)
        self.query_start = torch.arange(0, (BATCH+1)*VERIFY, VERIFY, **device)
        self.states = torch.empty((BATCH, VERIFY, 32, 128, 128), dtype=torch.float32, device="cuda")
        self.d = torch.empty((BATCH,32,WINDOW,128), dtype=torch.bfloat16, device="cuda")
        self.k = torch.empty((BATCH,16,WINDOW,128), dtype=torch.bfloat16, device="cuda")
        self.g = torch.empty((BATCH,32,WINDOW), dtype=torch.float32, device="cuda")
        self.beta = torch.empty_like(self.g)
        self.rawv = torch.empty_like(self.d)
        self.rawk = torch.empty_like(self.k)
        self.out = torch.empty((BATCH*VERIFY,32,128), dtype=torch.bfloat16, device="cuda")
        self.pos = torch.zeros(BATCH, **device)
        self.base = torch.zeros_like(self.pos)
        self.flush = torch.zeros(BATCH, dtype=torch.int8, device="cuda")

    def reset(self):
        self.state.copy_(self.initial)
        self.pos.zero_()
        self.base.zero_()
        self.flush.zero_()

    def step(self, row):
        if self.engine == "Snapshot":
            q, k, v = (row[key].unsqueeze(0) for key in ("q","k","v"))
            self.verify_kernel.target_verify(
                A_log=row["a_log"], dt_bias=row["dt_bias"], q=q, k=k, v=v, a=row["a"], b=row["b"],
                ssm_states=self.state, cache_indices=self.slots, query_start_loc=self.query_start,
                intermediate_states_buffer=self.states, intermediate_state_indices=self.slots,
                cache_steps=VERIFY, retrieve_parent_token=None,
            )
            fused_mamba_state_scatter_with_mask(self.state[None], self.states[None], self.slots, row["last"])
        else:
            gdn_replayssm_spec_decode(
                q=row["q"], k=row["k"], v=row["v"], a=row["a"], b=row["b"], A_log=row["a_log"],
                dt_bias=row["dt_bias"], checkpoint_state=self.state, d_cache=self.d, k_cache=self.k,
                g_cache=self.g, rawv_cache=self.rawv, rawk_cache=self.rawk, beta_cache=self.beta, out=self.out,
                query_start_loc=self.query_start, ssm_state_indices=self.slots, write_pos=self.pos,
                cache_base=self.base, is_flush=self.flush, max_cache_len=WINDOW, max_spec_len=VERIFY,
                null_block_id=-1,
            )
            commit_gdn_replayssm_spec(self.pos, self.base, self.flush, row["accepted"], self.slots, WINDOW,
                                     VERIFY, null_block_id=-1)

    def capture(self, diagnostic):
        self.reset()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        clocks = []
        with torch.cuda.graph(graph):
            for row in self.inputs:
                if diagnostic:
                    start = torch.cuda.Event(enable_timing=True, external=True)
                    end = torch.cuda.Event(enable_timing=True, external=True)
                    start.record()
                self.step(row)
                if diagnostic:
                    end.record()
                    clocks.append((start, end))
        return graph, clocks

    def measure(self):
        self.reset()
        for flag, row in zip(self.flushes, self.inputs):
            if self.engine == "Replay":
                assert bool(self.flush[0]) == flag
            self.step(row)
        torch.cuda.synchronize()
        graph, _ = self.capture(False)
        self.reset()
        graph.replay()
        torch.cuda.synchronize()
        repetitions = []
        for _ in range(9):
            self.reset()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            repetitions.append(1000*start.elapsed_time(end))
        diagnostic, clocks = self.capture(True)
        self.reset()
        diagnostic.replay()
        torch.cuda.synchronize()
        per_round_us = [1000*x.elapsed_time(y) for x,y in clocks]
        return repetitions, per_round_us


def main():
    parser = ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("Snapshot", "Replay"))
    args = parser.parse_args()
    if args.profile:
        trajectory = Trajectory(args.trace, args.profile)
        graph, _ = trajectory.capture(False)
        trajectory.reset()
        graph.replay()
        torch.cuda.synchronize()
        trajectory.reset()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return

    output = {}
    for engine in ("Snapshot","Replay"):
        trajectory = Trajectory(args.trace, engine)
        totals, per_round = trajectory.measure()
        count = len(trajectory.inputs)
        rows = []
        for i, (flush, elapsed) in enumerate(zip(trajectory.flushes, per_round)):
            rows.append(dict(round=i, elapsed_us=elapsed, merged=engine=="Replay" and flush,
                             accepted=int(trajectory.inputs[i]["accepted"][0])))
        output[engine] = dict(
            batch=BATCH, positions=VERIFY, buffer=WINDOW, source_trace=str(args.trace),
            batch_construction="Replicated one real GSM8K layer-0 trace into 32 independent state slots.",
            count=count, repeat_total_us=totals, repeat_us_per_round=[x/count for x in totals],
            rounds=rows, full_state_bytes_per_slot=trajectory.state[0].numel()*trajectory.state.element_size(),
        )
        del trajectory
        torch.cuda.empty_cache()
    write(args.output, output)


if __name__ == "__main__":
    main()
