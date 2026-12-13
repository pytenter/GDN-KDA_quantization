"""Isolated entry point for the existing 32K B-Replay benchmark."""

from hashlib import file_digest
import os
from pathlib import Path
import sys

import long_decode


def install():
    import attention

    long_decode.table_a.install()
    output = Path(os.environ["REPLAY_LONG_OUTPUT"])
    route = os.environ["GDN_VERIFY_ROUTE"]
    diagnostic = os.environ.get("GDN_VERIFY_CHECK")
    attention.install(route, output, diagnostic is not None)
    long_decode.install_trace(output, os.environ["REPLAY_LONG_PROFILE"] == "1")
    if diagnostic is not None:
        from qualification import install as qualify

        qualify(output, Path(os.environ["GDN_VERIFY_REFERENCE"]), diagnostic)


def main():
    import attention

    long_decode.install = install
    if os.environ.get("GDN_VERIFY_CHECK"):
        long_decode.CAP = 128
    result = long_decode.main()
    output = Path(sys.argv[3])
    files = ("attention.py", "compare.py", "qualification.py")
    hashes = {}
    for name in files:
        with Path(__file__).with_name(name).open("rb") as stream:
            hashes[name] = file_digest(stream, "sha256").hexdigest()
    long_decode.table_a.write(output / "split-protocol.json", dict(
        route=os.environ["GDN_VERIFY_ROUTE"],
        diagnostic=os.environ.get("GDN_VERIFY_CHECK"),
        source_sha256=hashes, native_attention_sha256=attention.NATIVE_HASHES,
        split_count=attention.SPLITS if os.environ["GDN_VERIFY_ROUTE"] == "grouped" else None,
        replay_ring=16, candidate_positions=4, target_history="full", draft_history="full",
    ))
    return result


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    raise SystemExit(main())
