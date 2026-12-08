"""Run the same GDN B and F benchmark with exact 32K archive prefixes."""

import argparse
from array import array
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "pro6000_vllm_lq_fast_f_stage0"
sys.path.insert(1, str(STAGE))
import refresh_case
import stage0_case

LENGTH = 32768
VARIANTS = ("full_b", "shared_f", "shared_refresh_f")
# Frozen Qwen template end of user turn and assistant generation preamble.
CHAT_SUFFIX = array("I", (248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271))


def load_inputs(base, model, length, batch):
    assert model == "gdn" and length == LENGTH
    book_path = base / "assets/prompts.json"
    book = stage0_case.run_case.read(book_path)
    cases = book["ordered"][:batch]
    assert len(set(cases)) == batch
    ids, manifest = {}, {}
    for case in cases:
        entry = book["inputs"][case]["inputs"]
        raw = (book_path.parent / "tokens" / f"{case}.32K.u32").read_bytes()
        assert sha256(raw).hexdigest() == entry["32K"]["sha256"]
        source = array("I")
        source.frombytes(raw)
        assert len(source) >= LENGTH and source[-len(CHAT_SUFFIX):] == CHAT_SUFFIX
        shorter = source[:8192-len(CHAT_SUFFIX)] + CHAT_SUFFIX
        assert sha256(shorter.tobytes()).hexdigest() == entry["8192"]["sha256"]
        ids[case] = source[:LENGTH-len(CHAT_SUFFIX)] + CHAT_SUFFIX
        manifest[case] = dict(tokens=LENGTH, sha256=sha256(ids[case].tobytes()).hexdigest())
    return ids, manifest, sha256(book_path.read_bytes()).hexdigest()


def source_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def run(args):
    stage0_case.LENGTH = LENGTH
    stage0_case.run_case.measure.load_inputs = load_inputs
    if args.variant == "shared_refresh_f":
        refresh_case.run(args)
    else:
        stage0_case.run(args)
    path = args.out / "manifest.json"
    manifest = stage0_case.run_case.read(path)
    manifest["length_benchmark"] = dict(exact_prefix_tokens=LENGTH, variant=args.variant, source_sha256=source_hash())
    stage0_case.run_case.measure.save(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", type=Path, default=Path(stage0_case.run_case.measure.DEFAULT_BASE))
    parser.add_argument("--batch", required=True, type=int, choices=(2, 32))
    parser.add_argument("--repeat", required=True, type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert (args.batch, args.repeat) == (2, 0) if args.check else args.batch == 32 and args.repeat > 0
    run(args)


if __name__ == "__main__":
    main()
