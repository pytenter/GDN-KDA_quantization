"""Freeze raw item identities, then use the deployed tokenizer to encode prompts."""
import argparse
import csv
from datetime import date, datetime
from hashlib import sha1, sha256
import json
from pathlib import Path
import random
import re

from protocol import DATASETS, digest, read, save, target_path, token_hash


def prepare_gpqa(csv_path, out):
    raw = csv_path.read_bytes()
    blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    assert blob == "7589e3e467d69a1dceb126a60c4108d6d4f1d166"
    cases, gold = [], {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        source = sorted(csv.DictReader(handle), key=lambda row: row["Record ID"])
    for number, row in enumerate(source, 1):
        item_id = row["Record ID"]
        case = f"gpqa_{number:03d}"
        answers = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
        indices = list(range(4))
        random.Random(sha256(f"gpqa-diamond-option-order-1/{item_id}".encode()).digest()).shuffle(indices)
        labels = "ABCD"
        options = "\n".join(f"{letter}. {answers[index]}" for letter, index in zip(labels, indices))
        content = f"{row['Question'].strip()}\n\n{options}\n\nGive your final answer as a single letter A, B, C, or D on the final line."
        cases.append(dict(id=case, question_id=item_id, messages=[dict(role="user", content=content)]))
        gold[case] = labels[indices.index(0)]
    assert len(cases) == len({r["question_id"] for r in cases}) == DATASETS["gpqa"]["size"]
    save(out / "gpqa-items.json", dict(dataset=DATASETS["gpqa"], source_blob=blob, source_sha256=digest(csv_path),
                                      option_order_seed=1, cases=cases), exclusive=True)
    save(out / "gpqa-gold.json", gold, exclusive=True)


def coding_messages(row):
    # LiveCodeBench's official generic chat question format, with the model's own
    # thinking template applied separately on the deployment host.
    system = ("You are an expert Python programmer. You will be given a question "
              "(problem specification) and will generate a correct Python program that matches "
              "the specification and passes all tests.")
    content = f"### Question:\n{row['question_content']}\n\n"
    starter = row["starter_code"]
    if starter:
        content += ("### Format: You will use the following starter code to write the solution to the problem "
                    "and enclose your code within delimiters.\n")
    else:
        content += ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
                    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
                    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and "
                    "writes output to STDOUT.\n")
    content += f"```python\n{starter or '# YOUR CODE HERE'}\n```\n\n"
    content += "### Answer: (use the provided format with backticks)\n\n"
    return [dict(role="system", content=system), dict(role="user", content=content)]


def prepare_lcb(shards, metadata, out):
    config = DATASETS["lcb"]
    low, high = map(date.fromisoformat, (config["start"], config["end"]))
    source = [row for row in read(metadata) if re.fullmatch(r"test[2-6]?\.jsonl", row["path"])]
    assert len(source) == 6
    selected, checks = [], []
    for info in sorted(source, key=lambda row: row["path"]):
        path = shards / info["path"]
        sha = digest(path)
        assert sha == info["lfs"]["oid"] and path.stat().st_size == info["size"]
        total = included = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                total += 1
                if low <= datetime.fromisoformat(row["contest_date"]).date() <= high:
                    selected.append(row)
                    included += 1
        checks.append(dict(shard=path.name, sha256=sha, rows=total, selected=included))
    selected.sort(key=lambda r: (r["contest_date"], r["platform"], r["question_id"]))
    assert len(selected) == len({r["question_id"] for r in selected}) == config["size"]
    cases = []
    for number, row in enumerate(selected, 1):
        case = f"lcb_{number:03d}"
        cases.append(dict(id=case, question_id=row["question_id"], contest_date=row["contest_date"],
                          platform=row["platform"], messages=coding_messages(row)))
        save(out / "lcb-tests" / f"{case}.json", row, exclusive=True)
    save(out / "lcb-items.json", dict(dataset=config, shards=checks, cases=cases), exclusive=True)


def encode(model, base, run, tasks):
    from transformers import AutoTokenizer

    target = target_path(model, base)
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=model == "kda")
    source_files = {p.name: digest(p) for p in target.iterdir()
                    if p.name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                                  "generation_config.json", "config.json", "model.safetensors.index.json")}
    combined = {}
    for task in tasks:
        source = run / "data" / f"{task}-items.json"
        dataset = read(source)
        assert dataset["dataset"] == DATASETS[task]
        cases = []
        for ordinal, row in enumerate(dataset["cases"], 1):
            kwargs = dict(add_generation_prompt=True, enable_thinking=True)
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, **kwargs)
            encoded = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False, **kwargs)
            ids = list(encoded)
            assert "<think>" in prompt[-50:] and "</think>" not in prompt[-50:]
            assert ids == tokenizer(prompt, add_special_tokens=False).input_ids
            cap = 262144 - len(ids) - 512 if model == "kda" else 81920
            assert cap > 0
            cases.append(dict(id=row["id"], question_id=row["question_id"], ordinal=ordinal, ids=ids,
                              prompt=prompt, prompt_sha=token_hash(ids), cap=cap))
        assert len(cases) == DATASETS[task]["size"]
        value = dict(model=model, task=task, source_sha256=digest(source), tokenizer=source_files,
                     min_prompt_tokens=min(len(r["ids"]) for r in cases),
                     max_prompt_tokens=max(len(r["ids"]) for r in cases), cases=cases)
        save(run / "data" / f"{model}-{task}.json", value, exclusive=True)
        combined[task] = dict(min_prompt_tokens=value["min_prompt_tokens"], max_prompt_tokens=value["max_prompt_tokens"],
                              cases=len(cases), sha256=digest(run/"data"/f"{model}-{task}.json"))
    print(json.dumps(combined), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gpqa = sub.add_parser("gpqa")
    gpqa.add_argument("csv_path", type=Path)
    gpqa.add_argument("out", type=Path)
    lcb = sub.add_parser("lcb")
    lcb.add_argument("shards", type=Path)
    lcb.add_argument("metadata", type=Path)
    lcb.add_argument("out", type=Path)
    tokenizer = sub.add_parser("encode")
    tokenizer.add_argument("model", choices=("gdn", "kda"))
    tokenizer.add_argument("base", type=Path)
    tokenizer.add_argument("run", type=Path)
    tokenizer.add_argument("tasks", nargs="+", choices=tuple(DATASETS))
    args = parser.parse_args()
    if args.command == "gpqa":
        prepare_gpqa(args.csv_path, args.out)
    elif args.command == "lcb":
        prepare_lcb(args.shards, args.metadata, args.out)
    else:
        encode(args.model, args.base, args.run, args.tasks)


if __name__ == "__main__":
    main()
