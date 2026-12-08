"""Freeze the existing Ling prompts and apply the GDN 4K construction in Ling token coordinates."""
from array import array
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

from pyarrow.parquet import read_table
from transformers import AutoTokenizer

root, qwen = map(Path, sys.argv[1:])
source = root / "inputs/throughput_32k.parquet"
protocol = json.loads((qwen / "assets/dataset.json").read_bytes())
qwen_book = json.loads((qwen / "assets/prompts.json").read_bytes())
known = json.loads((root / "inputs/ling_historical.json").read_bytes())
assert qwen_book["original16"] == known["ids"]
with source.open("rb") as stream:
    assert file_digest(stream, "sha256").hexdigest() == protocol["parquet_sha256"]
cases = qwen_book["ordered"] + [qwen_book["warm"]]
wanted = set(cases)
texts = {}
for row in read_table(source, columns=["question_id", "category", "turns"]).to_pylist():
    case = row["question_id"]
    if case not in wanted:
        continue
    assert case not in texts and row["category"] == "low_entropy" and len(row["turns"]) == 1
    texts[case] = row["turns"][0]
assert set(texts) == wanted
tokenizer = AutoTokenizer.from_pretrained(root / "assets/Ling-3.0-tiny", local_files_only=True,
                                         trust_remote_code=True)
output = root / "inputs/ling_tokens"
output.mkdir(exist_ok=True)
inputs = {}
for case in cases:
    chat = tokenizer.apply_chat_template([dict(role="user", content=texts[case])],
                                         add_generation_prompt=True, enable_thinking=False, tokenize=False)
    tokens = tokenizer(chat, add_special_tokens=False).input_ids
    source_digest = sha256(texts[case].encode()).hexdigest()
    assert source_digest == qwen_book["inputs"][case]["text_sha256"]
    closure = tokenizer.eos_token_id
    close = len(tokens) - 1 - tokens[::-1].index(closure)
    suffix = tokens[close:]
    assert 0 < len(suffix) < 64 and close < len(tokens) - 1
    records = {}
    for label, ids in (("32K", tokens), ("4096", tokens[:4096 - len(suffix)] + suffix)):
        raw = array("I", ids).tobytes()
        digest = sha256(raw).hexdigest()
        if label == "32K" and case in known["input_tokens"]:
            old = known["input_tokens"][case]
            assert (len(ids), digest) == (old["pad"], old["sha256"]), case
        records[label] = dict(n=len(ids), sha256=digest)
        (output / f"{case}.{label}.u32").write_bytes(raw)
    inputs[case] = dict(text_sha256=source_digest, inputs=records)
(root / "inputs/ling_prompts.json").write_text(json.dumps(dict(
    revision=qwen_book["revision"], ordered=qwen_book["ordered"], original16=known["ids"],
    warm=qwen_book["warm"], inputs=inputs), indent=2) + "\n")
print(f"Ling inputs frozen: {len(cases)} prompts, all original 16 hashes matched.", flush=True)
