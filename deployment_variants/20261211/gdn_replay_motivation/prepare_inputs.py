"""Freeze the dataset rows and tokenize them with the existing Qwen template."""

from argparse import ArgumentParser
from array import array
from hashlib import file_digest, sha256
import json
from pathlib import Path

from pyarrow.parquet import read_table
from transformers import AutoTokenizer

GSM_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SPEED_REVISION = "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
GSM_SHA = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
SPEED8_SHA = "ffd5542634aad89bbf9ff54a4e3040952e509ffa35ef93abdb3bd94be987327a"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(tokenizer, case_id, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    return dict(id=case_id, input_ids=ids, prompt_tokens=len(ids),
                input_sha256_uint32le=sha256(array("I", ids).tobytes()).hexdigest(),
                text_sha256=sha256(text.encode()).hexdigest())


def speed_rows(path):
    return {
        row["question_id"]: row["turns"][0]
        for row in read_table(path).to_pylist()
        if row["category"] == "low_entropy" and len(row["turns"]) == 1
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--gsm-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    folder = root / "inputs"
    tok = AutoTokenizer.from_pretrained(root / "models/Qwen3.5-9B", local_files_only=True)
    gsm_path = folder / "gsm8k-test.parquet"
    assert digest(gsm_path) == GSM_SHA
    gsm = read_table(gsm_path, columns=["question"]).to_pylist()
    assert len(gsm) == 1319
    encoded = [encode(tok, f"gsm8k_{i:04d}", row["question"]) for i, row in enumerate(gsm[:272])]
    write(folder / "gsm8k.json", dict(dataset="openai/gsm8k", revision=GSM_REVISION, split="main/test",
          parquet_sha256=GSM_SHA, cases=encoded[:256], warm=encoded[256:]))
    if args.gsm_only:
        return

    speed8 = folder / "throughput_8k.parquet"
    assert digest(speed8) == SPEED8_SHA
    rows = speed_rows(speed8)
    ids = sorted(rows, key=lambda key: sha256(("gdn-replay-motivation-8k-v1:" + key).encode()).digest())
    records = []
    for key in ids:
        record = encode(tok, key, rows[key])
        if 7168 <= record["prompt_tokens"] <= 10240:
            records.append(record)
        if len(records) == 17:
            break
    assert len(records) == 17
    write(folder / "speed8.json", dict(dataset="nvidia/SPEED-Bench", revision=SPEED_REVISION,
          split="throughput_8k/test", parquet_sha256=SPEED8_SHA, cases=records[:16], warm=records[16:],
          selection="Low-entropy single-turn rows of 7168–10240 Qwen tokens, sorted by salted SHA-256 ID."))

    old = root / "historical-32k"
    plan = json.loads((old / "dataset.json").read_bytes())
    prior = json.loads((old / "input_manifest.json").read_bytes())
    speed32 = old / "inputs/throughput_32k.parquet"
    assert plan["revision"] == SPEED_REVISION and digest(speed32) == plan["parquet_sha256"]
    rows = speed_rows(speed32)
    ids = [*plan["initial"], plan["warm_prompt"]]
    records = [encode(tok, key, rows[key]) for key in ids]
    for record in records:
        previous = prior[record["id"]]
        assert all(record[k] == previous[k] for k in ("input_sha256_uint32le", "prompt_tokens", "text_sha256"))
    write(folder / "speed32.json", dict(dataset="nvidia/SPEED-Bench", revision=SPEED_REVISION,
          split="throughput_32k/test", parquet_sha256=plan["parquet_sha256"],
          historical_input_match=True, cases=records[:16], warm=records[16:]))


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)
    print(path.name, len(payload["cases"]), min(x["prompt_tokens"] for x in payload["cases"]),
          max(x["prompt_tokens"] for x in payload["cases"]), digest(path), flush=True)


if __name__ == "__main__":
    main()
