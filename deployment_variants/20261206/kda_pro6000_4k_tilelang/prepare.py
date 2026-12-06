"""Stage the public runner and regenerate the frozen Ling token files."""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
import sys


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2] / "results/kda_pro6000_4k_tilelang"
PARQUET_SHA256 = "735201536f229e81646c119569856aa276d8c66411c4b16e097c6e7dfe89bc8a"
INPUT_SHA256 = "f6155e0728911be767cc99ad8b8f01420d3127b40648a14636e7dae0d7ccb835"


def digest(path):
    content = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            content.update(block)
    return content.hexdigest()


def main():
    parser = ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=PUBLIC / "inputs.json")
    parser.add_argument("--model-files", type=Path, default=PUBLIC / "model_files.json")
    args = parser.parse_args()
    from pyarrow.parquet import read_table
    from transformers import AutoTokenizer

    assert sys.byteorder == "little" and array("I").itemsize == 4
    assert digest(args.parquet) == PARQUET_SHA256
    frozen = args.inputs.read_bytes()
    assert sha256(frozen).hexdigest() == INPUT_SHA256
    book = json.loads(frozen)
    location = args.model.resolve(strict=True)
    snapshot = json.loads(args.model_files.read_bytes())
    for name, entry in snapshot["files"].items():
        path = location / name
        assert path.stat().st_size == entry["size"] and digest(path) == entry["sha256"], name

    cases = book["ordered"] + [book["warm"]]
    wanted = set(cases)
    texts = {}
    for row in read_table(args.parquet, columns=["question_id", "category", "turns"]).to_pylist():
        case = row["question_id"]
        if case in wanted:
            assert case not in texts and row["category"] == "low_entropy" and len(row["turns"]) == 1
            texts[case] = row["turns"][0]
    assert set(texts) == wanted == set(book["inputs"])
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True, trust_remote_code=True)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        parser.error("Use an empty workspace for a new frozen input set")
    output = work / "inputs/ling_tokens"
    output.mkdir(parents=True)
    for case in cases:
        text = texts[case]
        expected = book["inputs"][case]
        assert sha256(text.encode()).hexdigest() == expected["text_sha256"]
        chat = tokenizer.apply_chat_template([dict(role="user", content=text)], add_generation_prompt=True,
                                             enable_thinking=False, tokenize=False)
        tokens = tokenizer(chat, add_special_tokens=False).input_ids
        close = len(tokens) - 1 - tokens[::-1].index(tokenizer.eos_token_id)
        suffix = tokens[close:]
        assert 0 < len(suffix) < 64 and close < len(tokens) - 1
        for label, seq in (("32K", tokens), ("4096", tokens[:4096 - len(suffix)] + suffix)):
            raw = array("I", seq).tobytes()
            assert dict(n=len(seq), sha256=sha256(raw).hexdigest()) == expected["inputs"][label], (case, label)
            (output / f"{case}.{label}.u32").write_bytes(raw)
    (work / "inputs/ling_prompts.json").write_bytes(frozen)
    for folder in ("assets", "logs", "qualification", "results"):
        (work / folder).mkdir()
    (work / "assets/Ling-3.0-tiny").symlink_to(location, target_is_directory=True)
    for folder in ("source", "diagnostics"):
        copytree(HERE / folder, work / folder, ignore=ignore_patterns("__pycache__"))
    print(f"Verified {len(snapshot['files'])} model files and {2 * len(cases)} token fingerprints in {work}")


if __name__ == "__main__":
    main()
