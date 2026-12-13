"""Reuse the frozen long-decode command with isolated experiment hooks."""

import os
from pathlib import Path

import compare
import long_decode as baseline


def configure():
    os.environ["GDN_STUDY_MODE"] = "positions"
    import study

    native_trace = baseline.install_trace
    study.configure()
    baseline.install_trace = native_trace
    native = compare.install
    mode = os.environ["GDN_TUNE_MODE"]
    assert mode in {"capture", "winner", "short"}

    def install():
        import attention

        path = Path(os.environ["REPLAY_LONG_OUTPUT"])
        if mode != "capture":
            if os.environ["GDN_VERIFY_ROUTE"] == "grouped":
                attention.SPLITS = int(os.environ["GDN_TUNE_SPLITS"])
                assert attention.SPLITS in (2, 4, 8, 16, 32)
            else:
                from upstream import install_live

                install_live()
        native()
        if mode == "capture":
            from capture import install as hook
        elif mode == "winner":
            from stages import install as hook
        else:
            from short import install as hook
        hook(path)

    compare.install = install


if __name__ in ("__main__", "__mp_main__"):
    configure()
    if __name__ == "__mp_main__":
        compare.install()
    else:
        raise SystemExit(compare.main())
