"""Short diagnostic using the exact prior engine configurations and input IDs."""

import os
from pathlib import Path
import sys

import compare
import long_decode as base


def configure():
    input_name = sys.argv[1]
    cap = {"speed32": 144, "aime30": 512}[input_name]
    original_trace = base.install_trace
    if input_name == "aime30":
        os.environ["GDN_STUDY_MODE"] = "positions"
        import study

        study.configure()
        study.MILESTONES = (cap,)
        base.install_trace = original_trace
    measure = base.measure
    audit = base.audit
    install = compare.install

    def short_measure(engine, cases, ids, _original_cap):
        return measure(engine, cases, ids, cap)

    def short_audit(rows, frames, cases, ids, _original_cap):
        return audit(rows, frames, cases, ids, cap)

    def instrument():
        from fork_trace import install as install_probe

        install()
        install_probe(Path(os.environ["REPLAY_LONG_OUTPUT"]), input_name, cap)

    base.measure = short_measure
    base.audit = short_audit
    compare.install = instrument


if __name__ in ("__main__", "__mp_main__"):
    configure()
    if __name__ == "__mp_main__":
        compare.install()
    else:
        raise SystemExit(compare.main())
