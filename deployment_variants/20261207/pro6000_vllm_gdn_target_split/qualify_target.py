"""Qualify GDN grouped target attention against paged FA2 and a causal oracle."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

import grouped_target
from grouped_target import target_attention


PAGE_SIZE = 544
MAX_LENGTH = 33792
VERIFY_WIDTH = 4
QUERY_HEADS, KV_HEADS, HEAD_DIM = 16, 4, 256
SCALE = HEAD_DIM ** -0.5
TOLERANCE = dict(atol=0.002, rtol=0.02)


def inputs(batch):
    """Use the production K|V view and shuffle physical pages across requests."""
    pages_per_request = (MAX_LENGTH + PAGE_SIZE - 1) // PAGE_SIZE
    pages = batch * pages_per_request + 1
    storage = torch.randn((pages, KV_HEADS, PAGE_SIZE, 2 * HEAD_DIM),
                          dtype=torch.bfloat16, device="cuda")
    keys, values = storage.transpose(1, 2).split(HEAD_DIM, dim=-1)
    table = (torch.randperm(pages - 1, dtype=torch.int32, device="cuda") + 1).view(batch, pages_per_request)
    starts = torch.arange(0, VERIFY_WIDTH * (batch + 1), VERIFY_WIDTH, dtype=torch.int32, device="cuda")
    lengths = 32768 + (37 * torch.arange(batch, dtype=torch.int32, device="cuda")) % 640
    # The packed candidates of the first two requests straddle page boundaries.
    lengths[0] = PAGE_SIZE * 61 + 2
    lengths[1] = PAGE_SIZE * 60 + 2
    if batch > 2:
        # This request has empty splits, while the same launch still sees 32K histories.
        lengths[-1] = 13
    query = torch.randn((batch * VERIFY_WIDTH, QUERY_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    return query, keys, values, starts, lengths, table


def fa2_reference(data, out=None):
    query, keys, values, starts, lengths, table = data
    return flash_attn_varlen_func(
        q=query, k=keys, v=values, out=out, cu_seqlens_q=starts, seqused_k=lengths, block_table=table,
        max_seqlen_q=VERIFY_WIDTH, max_seqlen_k=MAX_LENGTH, causal=True, softmax_scale=SCALE, fa_version=2,
    )


def fp32_reference(data, request_ids):
    query, keys, values, _, lengths, table = data
    outputs = []
    for request in request_ids:
        end = int(lengths[request])
        positions = torch.arange(end, device=query.device)
        pages = table[request, positions // PAGE_SIZE]
        offsets = positions % PAGE_SIZE
        row = query[request * VERIFY_WIDTH:(request + 1) * VERIFY_WIDTH].float()
        forbidden = positions[None, :] > positions[-VERIFY_WIDTH:, None]
        heads = []
        for kv_head in range(KV_HEADS):
            start = kv_head * (QUERY_HEADS // KV_HEADS)
            stop = (kv_head + 1) * (QUERY_HEADS // KV_HEADS)
            k = keys[pages, offsets, kv_head].float()
            v = values[pages, offsets, kv_head].float()
            logits = (row[:, start:stop, :] @ k.T) * SCALE
            logits.masked_fill_(forbidden[:, None, :], float("-inf"))
            heads.append(logits.softmax(dim=-1) @ v)
        outputs.append(torch.cat(heads, dim=1))
    return torch.cat(outputs)


def compare(output, expected):
    actual = output.float()
    reference = expected.float()
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    torch.testing.assert_close(actual, reference, **TOLERANCE)
    diff = actual - reference
    return dict(max_abs=diff.abs().max().item(), rmse=diff.square().mean().sqrt().item(),
                exact_bf16=int((output == expected.to(output.dtype)).sum()), elements=output.numel())


def warm_graph(run):
    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        run()
        run()
    current.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


def microbench(data, candidate_graph, steps):
    """Compare already captured attention kernels over identical buffers."""
    reference_graph = warm_graph(lambda: fa2_reference(data, out=torch.empty_like(data[0])))
    samples = {"fa2_ms": [], "grouped_ms": []}
    for _ in range(3):
        for name, graph in (("fa2_ms", reference_graph), ("grouped_ms", candidate_graph)):
            begin = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(steps):
                graph.replay()
            finish.record()
            finish.synchronize()
            samples[name].append(begin.elapsed_time(finish) / steps)
    return dict(steps=steps, samples=samples, medians={k: median(v) for k, v in samples.items()})


@torch.inference_mode()
def qualify(batch, microbench_steps):
    data = inputs(batch)
    query, keys, values, _, lengths, table = data
    storage_out = torch.empty_like(query)

    def run():
        output = target_attention(*data, SCALE, out=storage_out)
        assert output.data_ptr() == storage_out.data_ptr()
        return output

    eager = run().clone()
    graph = warm_graph(run)
    graph.replay()
    torch.testing.assert_close(storage_out, eager, atol=0, rtol=0)
    requests = sorted({0, batch // 2, batch - 1})
    rows = torch.tensor([req * VERIFY_WIDTH + row for req in requests for row in range(VERIFY_WIDTH)],
                        device=query.device)

    def check():
        return dict(fa2=compare(storage_out, fa2_reference(data)),
                    fp32=compare(storage_out[rows], fp32_reference(data, requests)))

    results = {"initial": check()}
    initial_lengths = lengths.tolist()
    original = storage_out.clone()
    lengths[0].sub_(45)
    lengths[1].add_(17)
    graph.replay()
    assert not torch.equal(storage_out[:2 * VERIFY_WIDTH], original[:2 * VERIFY_WIDTH])
    results["changed_causal_lengths"] = check()

    original = storage_out.clone()
    # Move every live page, without redirecting a row to the reserved null page.
    table.copy_((table - 1 + 7) % (keys.shape[0] - 1) + 1)
    graph.replay()
    assert not torch.equal(storage_out, original)
    results["changed_physical_pages"] = check()

    original = storage_out.clone()
    future = int(lengths[0]) - 1
    page = int(table[0, future // PAGE_SIZE])
    saved = values[page, future % PAGE_SIZE, :, 0].clone()
    values[page, future % PAGE_SIZE, :, 0].add_(128)
    graph.replay()
    torch.testing.assert_close(storage_out[:VERIFY_WIDTH - 1], original[:VERIFY_WIDTH - 1], atol=0, rtol=0)
    assert not torch.equal(storage_out[VERIFY_WIDTH - 1], original[VERIFY_WIDTH - 1])
    results["future_value_mutation"] = check()
    values[page, future % PAGE_SIZE, :, 0].copy_(saved)

    metrics = microbench(data, graph, microbench_steps) if microbench_steps else None
    return dict(batch=batch, query_shape=list(query.shape), storage_strides=list(keys.stride()),
                initial_lengths=initial_lengths, final_lengths=lengths.tolist(),
                fp32_oracle_requests=requests, graph_replays_checked=4, variants=results,
                future_rows_exact=True, eager_graph_exact=True, kernel_microbench=metrics)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", choices=(2, 32), default=[2, 32])
    parser.add_argument("--microbench", type=int, default=0, metavar="STEPS")
    args = parser.parse_args()
    if args.microbench < 0:
        parser.error("--microbench must be nonnegative")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    gpu = torch.cuda.get_device_properties(0)
    gpu_uuid = str(gpu.uuid)
    assert gpu_uuid.removeprefix("GPU-") == "77ced253-a332-7481-b0a0-75d3237bf389"
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(1991)
    tested = [qualify(batch, args.microbench) for batch in args.batches]
    receipt = dict(qualified=True, gpu=gpu.name, gpu_uuid=gpu_uuid,
                   source_sha256=sha256(Path(grouped_target.__file__).read_bytes()).hexdigest(),
                   split_count=16, reference="vLLM FlashAttention-2 varlen paged plus independent FP32",
                   tolerance=TOLERANCE, results=tested)
    payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
