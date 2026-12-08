from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys

from pyarrow.parquet import read_table
from transformers import AutoTokenizer

root, model = map(Path, sys.argv[1:])
dataset = json.loads((root / "dataset.json").read_text())
source = root / "inputs/throughput_32k.parquet"
with source.open("rb") as stream:
    from hashlib import file_digest
    assert file_digest(stream, "sha256").hexdigest() == dataset["parquet_sha256"]
rows = read_table(source, columns=["question_id", "turns"], filters=[
    ("question_id", "in", dataset["initial"] + [dataset["warm_prompt"]])]).to_pylist()
assert len(rows) == 17 and len({row["question_id"] for row in rows}) == 17
assert sys.byteorder == "little" and array("I").itemsize == 4
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
folder = root / "tokens"
folder.mkdir(exist_ok=True)
receipt = {}
for row in rows:
    case = row["question_id"]
    text, = row["turns"]
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    tokens = tokenizer(prompt, add_special_tokens=False).input_ids
    assert 8192 < len(tokens) < 48128, (case, len(tokens))
    payload = array("I", tokens).tobytes()
    (folder / f"{case}.u32").write_bytes(payload)
    receipt[case] = dict(prompt_tokens=len(tokens), input_sha256_uint32le=sha256(payload).hexdigest(),
                         text_sha256=sha256(text.encode()).hexdigest())
(root / "input_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({case: row["prompt_tokens"] for case, row in receipt.items()}))
