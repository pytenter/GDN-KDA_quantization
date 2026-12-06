"""Pin the expanded SPEED-Bench corpus in native Qwen token coordinates."""
from array import array
from hashlib import file_digest, sha256
from pathlib import Path
import argparse
import json

from pyarrow.parquet import read_table
from transformers import AutoTokenizer

parse = argparse.ArgumentParser()
parse.add_argument("root", type=Path)
parse.add_argument("--checkpoint", type=Path)
parse.add_argument("--archive", type=Path)
a = parse.parse_args()
root = a.root
protocol = json.loads((root/"assets/dataset.json").read_text())
checkpoint = a.checkpoint or root/"assets/Qwen3.5-9B"
archive = a.archive or root/"assets/throughput_32k.parquet"
with archive.open("rb") as fd:
    assert file_digest(fd,"sha256").hexdigest() == protocol["parquet_sha256"]
table = read_table(archive)
with (root/"assets/corpus-schema.txt").open("w") as fd:
    fd.write(str(table.schema))
rows = table.to_pylist()
available = {}
for row in rows:
    case = row["question_id"]
    if (row["category"] != "low_entropy" or row["sub_category"] not in ("code_completion","code_debug")
            or row["multiturn"] or len(row["turns"]) != 1):
        continue
    assert case not in available
    available[case] = row["turns"][0]
original = protocol["initial"]
warm = protocol["warm_prompt"]
assert len(available) == protocol["eligible"] and set(original+[warm]) <= available.keys()
assert sorted(available,key=lambda case:sha256((protocol["salt"]+case).encode()).hexdigest())[:16] == original
salt = protocol["salt"]
remaining = sorted((case for case in available if case not in {*original,warm}),
                   key=lambda case:sha256((salt+case).encode()).hexdigest())
cases = (original + remaining)[:256]
assert len(cases) == len(set(cases)) == 256
tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
end_user = tok.convert_tokens_to_ids("<|im_end|>")
store = root/"assets/tokens"
store.mkdir(exist_ok=True)
ledger = {}
for case in cases + [warm]:
    chat = tok.apply_chat_template([dict(role="user",content=available[case])],
          add_generation_prompt=True,enable_thinking=False,tokenize=False)
    tokens = tok(chat, add_special_tokens=False).input_ids
    close = len(tokens)-1-tokens[::-1].index(end_user)
    assert len(tokens) > 16384 and 0 < close < len(tokens)-1
    suffix = tokens[close:]
    variants = {"32K":tokens}
    for size in (4096,8192,16384):
        variants[str(size)] = tokens[:size-len(suffix)] + suffix
    ledger[case] = dict(text_sha256=sha256(available[case].encode()).hexdigest(), inputs={})
    for label,ids in variants.items():
        payload = array("I",ids).tobytes()
        (store/f"{case}.{label}.u32").write_bytes(payload)
        ledger[case]["inputs"][label] = dict(n=len(ids),sha256=sha256(payload).hexdigest())
(root/"assets/prompts.json").write_text(json.dumps(dict(ordered=cases,warm=warm,inputs=ledger,
     revision=protocol["revision"],original16=original,short_rule="Retain the Qwen prompt start and closing user delimiter plus complete assistant generation suffix."),indent=2)+"\n")
