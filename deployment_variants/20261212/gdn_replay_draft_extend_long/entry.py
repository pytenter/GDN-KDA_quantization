"""Run the previously qualified draft split graph on the continuous fixture."""

from functools import wraps
import os
from pathlib import Path

import compare
import long_decode


def configure():
    os.environ["GDN_STUDY_MODE"] = "positions"
    import study

    original_trace = long_decode.install_trace
    study.configure()
    long_decode.install_trace = original_trace
    original_install = compare.install

    def install():
        import attention
        import draft_path
        import stages
        from runner import write
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
            EAGLEDraftExtendCudaGraphRunner,
        )

        output = Path(os.environ["REPLAY_LONG_OUTPUT"])
        attention.SPLITS = 32
        original_install()
        capture = draft_path.install(dict(route="grouped", capture=None))
        stages.install(output)
        replay = EAGLEDraftExtendCudaGraphRunner._replay_graph
        server_state = Scheduler.get_internal_state
        grouped_replays = 0

        @wraps(replay)
        def grouped(self, key, batch):
            nonlocal grouped_replays
            assert key.size == 1 and key.variant_label == "grouped"
            result = replay(self, key, batch)
            grouped_replays += 1
            return result

        @wraps(server_state)
        def state(self, *args, **kwargs):
            result = server_state(self, *args, **kwargs)
            assert ("grouped", 0, 4, 16, 4, 256) in capture
            write(output / "draft-extend-path.json", dict(
                route="grouped", actual_graph_replays_including_warmup=grouped_replays,
                captures=sorted(capture), history="full", splits=draft_path.SPLITS,
                split_partial="float32", merge="float32", persistent_kv="bfloat16",
            ))
            return result

        EAGLEDraftExtendCudaGraphRunner._replay_graph = grouped
        Scheduler.get_internal_state = state

    compare.install = install


if __name__ in ("__main__", "__mp_main__"):
    configure()
    if __name__ == "__mp_main__":
        compare.install()
    else:
        raise SystemExit(compare.main())
