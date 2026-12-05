"""Replay the very first proposal one token at a time in the same Engine."""
from argparse import ArgumentParser
import os
from pathlib import Path

import benchmark


def install():
    import numpy as np
    import torch
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.model_executor.model_runner import ModelRunner

    benchmark.install()
    trace = np.load(os.environ["DUAL_REPLAY_INPUT"], allow_pickle=False)
    tokens = trace["input_ids"].reshape(-1).tolist()
    positions = trace["positions"].reshape(-1).tolist()
    assert len(tokens) == len(positions) == 4
    out = benchmark.OUT
    active = out/"force-active"
    logits = []
    sample_position = 0
    sample = Sampler.forward
    forward = ModelRunner.forward

    def forced_sample(sampler, *args, **kwargs):
        nonlocal sample_position
        actual = sample(sampler, *args, **kwargs)
        if active.is_file() and sample_position < len(tokens):
            actual = torch.full_like(actual, tokens[sample_position])
            sample_position += 1
        return actual

    def observe(runner, batch, *args, **kwargs):
        result = forward(runner, batch, *args, **kwargs)
        if len(logits) < len(tokens) and active.is_file() and batch.forward_mode.is_decode():
            i = len(logits)
            assert result.can_run_graph
            assert batch.input_ids.reshape(-1).tolist() == [tokens[i]]
            assert batch.positions.reshape(-1).tolist() == [positions[i]]
            logits.append(result.logits_output.next_token_logits.detach().float().cpu().numpy()[0].copy())
            if len(logits) == len(tokens):
                np.savez(out/"ordinary-logits.npz", input_ids=np.asarray(tokens),
                         positions=np.asarray(positions), logits=np.stack(logits))
        return result

    Sampler.forward = forced_sample
    ModelRunner.forward = observe


def main():
    import numpy as np
    import sglang
    from sglang.srt.server_args import ServerArgs

    assert benchmark.ARM == "leap"
    trace = np.load(os.environ["DUAL_REPLAY_INPUT"], allow_pickle=False)
    tokens = trace["input_ids"].reshape(-1).tolist()
    protocol, _, _ = benchmark.inputs()
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    settings = ServerArgs.from_cli_args(parser.parse_args(benchmark.flags()))
    install()
    engine = sglang.Engine(server_args=settings)
    try:
        benchmark.OUT.joinpath("force-active").touch()
        result = benchmark.generate(engine, protocol["cases"]["aime26_01"]["ids"],
                                    protocol["sampler"], (), 5, False)
        assert result["tokens"][:4] == tokens and benchmark.OUT.joinpath("ordinary-logits.npz").is_file()
    finally:
        engine.shutdown()
    benchmark.write(benchmark.OUT/"complete.json", dict(four_ordinary_graph_rows=True, inputs=tokens))


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    main()
