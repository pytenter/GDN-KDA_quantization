"""Verify per-case files, export summaries, and attach CPU judge results."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from gpqa_grade import score_gpqa
from protocol import DATASETS, NAMES, TABLE_LOCK, digest, read, save, slot_cases, token_hash, utc


def result_path(root, model, task, mode, case):
    assert model in ("gdn", "kda") and task in DATASETS and 1 <= mode <= 6
    assert re.fullmatch(task + r"_\d{3}", case)
    return root / "cases" / model / task / str(mode) / case / "1" / "result.json"


def verify_result(root, model, task, mode, case, prepared_sha=None):
    path = result_path(root, model, task, mode, case["id"])
    row = read(path)
    if prepared_sha is None:
        prepared_sha = digest(root / "data" / f"{model}-{task}.json")
    expected = dict(model=model, task=task, configuration=mode, seed=1, case=case["id"],
                    question_id=case["question_id"], dataset=DATASETS[task],
                    input_sha256=case["prompt_sha"], prompt_tokens=len(case["ids"]), output_budget=case["cap"],
                    frozen_table_sha256=TABLE_LOCK, prepared_sha256=prepared_sha)
    assert all(row[k] == v for k, v in expected.items()), path
    assert row["output_sha256"] == token_hash(row["output_ids"])
    assert row["generated_tokens"] == len(row["output_ids"]) <= case["cap"]
    assert row["stop"] in ("eos", "length")
    assert (row["stop"] == "eos" or row["generated_tokens"] == case["cap"])
    manifest = Path(row["attempt"]) / "manifest.json"
    assert digest(manifest) == row["manifest_sha256"] and read(manifest)["prepared_sha256"] == prepared_sha
    return path, row


def staged(root, model, site, limit):
    task = "lcb"
    prepared = root / "data" / f"{model}-{task}.json"
    if not prepared.is_file():
        return []
    sha = digest(prepared)
    rows = []
    for mode in range(1, 7):
        for case in slot_cases(model, site, read(prepared)["cases"]):
            path = result_path(root, model, task, mode, case["id"])
            if not path.is_file() or path.with_name("score.json").is_file():
                continue
            _, r = verify_result(root, model, task, mode, case, sha)
            rows.append(dict(model=model, configuration=mode, site=site, case=case["id"],
                             question_id=case["question_id"], final_answer=r["final_answer"], result_sha256=digest(path)))
            if len(rows) == limit:
                return rows
    return rows


def receive(root, job, score):
    model, case_id, mode = job["model"], job["case"], int(job["configuration"])
    prepared = read(root / "data" / f"{model}-lcb.json")
    case = next(row for row in prepared["cases"] if row["id"] == case_id)
    path, row = verify_result(root, model, "lcb", mode, case)
    assert row["site"] == job["site"] and row["question_id"] == job["question_id"]
    assert score["result_sha256"] == job["result_sha256"] == digest(path)
    assert type(score["correct"]) is bool and score["status"] in ("scored", "invalid_model_answer")
    save(path.with_name("score.json"), score, exclusive=True)


def rows_at_site(root, model, site, *, cached=False):
    result = []
    for task in DATASETS:
        prepared = root / "data" / f"{model}-{task}.json"
        if not prepared.is_file():
            continue
        sha = digest(prepared)
        cases = slot_cases(model, site, read(prepared)["cases"])
        for mode in range(1, 7):
            for case in cases:
                path = result_path(root, model, task, mode, case["id"])
                if not path.is_file():
                    continue
                score_path = path.with_name("score.final.json" if task == "gpqa" else "score.json")
                score_sha = digest(score_path) if score_path.is_file() else None
                cache_path = path.with_name("summary-row.json")
                if cached and cache_path.is_file():
                    previous = read(cache_path)
                    if previous["score_sha256"] == score_sha and previous["prepared_sha256"] == sha:
                        result.append(previous)
                        continue
                _, row = verify_result(root, model, task, mode, case, sha)
                assert row["site"] == site
                result_sha = digest(path)
                if task == "gpqa":
                    score = score_gpqa(root, path, row, result_sha)
                    score_sha = digest(score_path)
                else:
                    score = read(score_path) if score_sha else {}
                if score:
                    assert score["result_sha256"] == result_sha and type(score["correct"]) is bool
                fields = ("model", "task", "configuration", "seed", "case", "question_id",
                          "prompt_tokens", "input_sha256", "output_budget", "generated_tokens",
                          "output_sha256", "stop", "site", "gpu_uuid", "thinking_closed")
                item = {field: row[field] for field in fields}
                item.update(correct=score.get("correct"), score_status=score.get("status", "generated_pending_score"),
                            result_sha256=result_sha, score_sha256=score_sha, prepared_sha256=sha,
                            final_answer=score.get("answer") if task == "gpqa" else None)
                if cached:
                    save(cache_path, item)
                result.append(item)
    return result


def summarize(out, rows, models, status):
    out.mkdir(parents=True, exist_ok=True)
    by_key = {}
    for row in rows:
        key = tuple(row[field] for field in ("model", "task", "configuration", "question_id", "seed"))
        assert key not in by_key, key
        by_key[key] = row
    data = []
    for model in models:
        for mode, label in enumerate(NAMES, 1):
            for task, dataset in DATASETS.items():
                subset = [r for r in rows if (r["model"], r["task"], r["configuration"]) == (model, task, mode)]
                assert len({r["prepared_sha256"] for r in subset}) <= 1
                completed = [r for r in subset if r["correct"] is not None]
                right = sum(r["correct"] for r in completed)
                scored = len(completed)
                expected = dataset["size"]
                assert right <= scored <= len(subset) <= expected
                data.append(dict(model=model, configuration=mode, label=label, task=task, expected=expected,
                                 generated=len(subset), scored=scored, correct=right,
                                 accuracy_scored=right/scored if scored else None,
                                 final_pass_at_1=right/expected if task == "lcb" and scored == expected else None,
                                 truncated=sum(r["stop"] == "length" for r in subset),
                                 invalid=sum(r["score_status"] == "invalid_model_answer" for r in completed),
                                 pending_score=len(subset)-scored, missing_generation=expected-len(subset)))
    expected = len(models)*2280
    scored = sum(r["scored"] for r in data)
    save(out / "summary.json", dict(expected=expected, validated_scored=scored, covered_models=models,
                                    all_closed=scored == expected, configurations=data, sites=status, time=utc()))
    if rows:
        fields = list(rows[0])
        with NamedTemporaryFile("w", newline="", dir=out, delete=False) as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            path = Path(output.name)
        path.replace(out / "cases.csv")
    return scored


def main():
    parser = ArgumentParser()
    parser.add_argument("operation", choices=("pending", "receive", "rows"))
    parser.add_argument("run", type=Path)
    parser.add_argument("model", choices=("gdn", "kda"))
    parser.add_argument("site")
    args = parser.parse_args()
    if args.operation == "pending":
        print(json.dumps(staged(args.run, args.model, args.site, limit=4)))
    elif args.operation == "receive":
        obj = json.load(sys.stdin)
        assert obj["job"]["model"] == args.model and obj["job"]["site"] == args.site
        receive(args.run, obj["job"], obj["score"])
    else:
        status = args.run / "sites" / args.site / "status.json"
        print(json.dumps(dict(rows=rows_at_site(args.run, args.model, args.site, cached=True),
                              status=read(status) if status.exists() else {"phase":"unstarted"})))


if __name__ == "__main__":
    main()
