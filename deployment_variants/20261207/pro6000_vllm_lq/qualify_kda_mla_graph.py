"""Compare packed causal MLA CUDA Graph replay with independent native rows."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from kda_mla_graph import causal_decode_rows, install_causal_mla_graph


def check_indexing():
    table = torch.tensor([[3, 6], [5, 9]], dtype=torch.int32)
    seq = torch.tensor([24, 30], dtype=torch.int32)
    starts = torch.tensor([0, 4, 7], dtype=torch.int32)
    pages, lengths, active = causal_decode_rows(table, seq, starts, 8)
    assert lengths.tolist() == [21, 22, 23, 24, 28, 29, 30, 1]
    assert pages.tolist() == [[3, 6]] * 4 + [[5, 9]] * 3 + [[0, 0]]
    assert active.tolist() == [True] * 7 + [False]
    return dict(causal_lengths=lengths.tolist(), non_padding_queries=int(active.sum()))


@torch.inference_mode()
def compare_native_graph():
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonDecodeMetadata,
        MLACommonMetadata,
    )
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

    original = TritonMLAImpl.forward_mqa
    receipt = install_causal_mla_graph()
    opts = dict(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(101)
    query = torch.randn((8, 16, 576), **opts)
    cache = torch.randn((8, 16, 576), **opts)
    table = torch.tensor([[2, 5, 3, 0], [1, 6, 7, 4]], device="cuda", dtype=torch.int32)
    seq = torch.tensor([23, 51], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    slots = torch.zeros(8, device="cuda", dtype=torch.int64)
    local = MLACommonDecodeMetadata(table, seq, None)
    meta = MLACommonMetadata(num_reqs=2, max_query_len=4, max_seq_len=64, num_actual_tokens=8,
                             query_start_loc=starts, slot_mapping=slots, num_decodes=2,
                             num_decode_tokens=8, num_prefills=0, decode=local)
    layer = SimpleNamespace(layer_name="model.layers.23.self_attn.attn", _k_scale=torch.ones((), device="cuda"))
    impl = SimpleNamespace(kv_lora_rank=512, scale=576**-0.5,
                           _sm_count=current_platform.num_compute_units(), dcp_world_size=1, is_sparse=False)

    def run():
        return TritonMLAImpl.forward_mqa(impl, query, cache, meta, layer)

    def reference():
        values, lses = [], []
        for row, final in enumerate(seq.tolist()):
            for position in range(4):
                length = torch.tensor([final - 3 + position], device="cuda", dtype=torch.int32)
                one = replace(meta, max_query_len=1, num_decodes=1, num_decode_tokens=1,
                              decode=MLACommonDecodeMetadata(table[row : row + 1], length, None))
                value, lse = original(impl, query[4 * row + position : 4 * row + position + 1], cache, one, layer)
                values.append(value)
                lses.append(lse)
        return torch.cat(values), torch.cat(lses)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values, lses = run()
    before = receipt()["rounds"]
    results = []
    for active in ([23, 51], [29, 44]):
        seq.copy_(torch.tensor(active, device="cuda", dtype=torch.int32))
        graph.replay()
        expected, expected_lse = reference()
        torch.testing.assert_close(values, expected, rtol=0, atol=0)
        torch.testing.assert_close(lses, expected_lse, rtol=0, atol=0)
        actual = receipt()["first_request_prefixes"]
        assert actual == list(range(active[0] - 3, active[0] + 1))
        results.append(dict(lengths=active, first_request_causal_lengths=actual,
                            output_exact=True, lse_exact=True))
    after = receipt()
    assert after["rounds"] - before == 2
    return dict(trials=results, graph_replays=2, receipt=after)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = dict(cpu=check_indexing())
    if args.cuda:
        output["cuda"] = compare_native_graph()
    text = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")
