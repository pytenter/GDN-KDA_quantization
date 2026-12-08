"""Reproduce the exact archived 32K Ling input for refresh qualification."""

from argparse import ArgumentParser
from array import array
import json
from pathlib import Path
import sys

from prepare_inputs import ROOT, digest, load_tokenizer, render, require


QUESTION = "24241fdceafa5e68b29f001f96a12e51"
INPUT_SHA = "949f5bec94675b567a3d86e2fd46a70372b7b277e0888790309e324959ebb86e"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--speedbench-prompts", type=Path, required=True)
    parser.add_argument("--ling-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "inputs/refresh/kda")
    args = parser.parse_args()
    archived = json.loads((ROOT / "inputs/kda/manifest.json").read_bytes())
    tokenizer = load_tokenizer(args.ling_tokenizer, archived["tokenizer_sha256"])
    with args.speedbench_prompts.open(encoding="utf-8") as stream:
        selected = [row for row in map(json.loads, stream) if row["question_id"] == QUESTION]
    require(len(selected) == 1 and len(selected[0]["turns"]) == 1, "missing unique archived 32K prompt")
    prompt = render(tokenizer, selected[0]["turns"][0])
    ids = tokenizer(prompt, add_special_tokens=False, truncation=False, verbose=False).input_ids
    words = array("I", ids)
    if sys.byteorder != "little":
        words.byteswap()
    raw = words.tobytes()
    require(len(ids) == 36552 and digest(raw) == INPUT_SHA, "32K qualification input differs from archival timing")
    args.output.mkdir(parents=True, exist_ok=True)
    ident = "refresh-32k"
    payload = args.output / f"{ident}.u32"
    document = args.output / "case.json"
    case = dict(id=ident, length=len(ids), prompt_sha256_uint32le=INPUT_SHA,
                question_id=QUESTION, dataset="SPEED-Bench v1.1 throughput_32k low_entropy",
                revision="fa4e669bee2a4393c56aa8ed05a7c667897f9590", qualification_only=True)
    if payload.exists():
        require(payload.read_bytes() == raw, "existing input does not match archived tokens")
    else:
        payload.write_bytes(raw)
    if document.exists():
        require(json.loads(document.read_bytes()) == case, "existing qualification manifest differs")
    else:
        document.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(ids)} tokens, SHA256 {INPUT_SHA}, {payload}")


if __name__ == "__main__":
    main()
