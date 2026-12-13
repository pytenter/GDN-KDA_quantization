"""Recompute fixed depths, exact ratio oracles and prompt-wise comparisons."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from prepare import DATASETS, DEPTHS, file_hash, read


def save_csv(path, rows):
    if rows:
        with path.open("w",newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)


def flatten(run, plan):
    rounds = []
    for prompt in plan["prompts"]:
        rid = prompt["key"]
        receipt_path = run/"receipts"/f"{rid}.json"
        if not receipt_path.exists():
            continue
        receipt = read(receipt_path)
        path = run/"prefixes"/f"{rid}.json"
        assert receipt["passed"] and file_hash(path) == receipt["prefix_sha256"]
        actual = read(path)
        assert len(actual) == len(prompt["samples"])
        assert receipt["output_sha256"] == prompt["archived_output_sha256"]
        for sample, actual_row in zip(prompt["samples"],actual):
            assert all(actual_row[key] == value for key,value in sample.items())
            fixed = {key:value for key,value in actual_row.items()
                     if key not in {"rounds","qualification_full_kv_sha256","eos_token_ids"}}
            rec = dict(prompt_id=prompt["prompt_id"],group=prompt["group"],prompt_key=rid,**fixed)
            expected = {(k,rep) for k in plan["draft_depths"] for rep in range(plan["repeats"])}
            assert len(actual_row["rounds"]) == len(expected)
            assert {(r["k"],r["repeat"]) for r in actual_row["rounds"]} == expected
            for row in actual_row["rounds"]:
                assert row["graph_width"] == row["k"]+1 and row["wall_ns"] > 0
                assert row["candidates"][0] == sample["anchor"]
                assert 1 <= len(row["output"]) <= len(row["raw_output"]) <= row["graph_width"]
                assert 1 <= len(row["reference_output"]) <= len(row["reference_raw_output"]) <= row["graph_width"]
                rounds.append(dict(**rec,**row,actual_n=len(row["output"]),ref_n=len(row["reference_output"])))
    return rounds


def has_exact_agreement(rows):
    return all(r["output"] == r["reference_output"] for r in rows)


def paired_summary(rounds):
    def order(r):
        return (r["group"],r["prompt_key"],r["position"],r["k"])

    for (_,_,_,k),group in groupby(sorted(rounds,key=order), key=order):
        rows = list(group)
        first = rows[0]
        times = [r["wall_ns"]/1e6 for r in rows]
        yield dict(
            group=first["group"],prompt_key=first["prompt_key"],prompt_id=first["prompt_id"],
            position=first["position"],region=first["region"],prefix_sha256=first["prefix_sha256"],
            snapshot_sha256=first["snapshot_sha256"],ring_write=first["physical_ring"][0],
            ring_flush=first["physical_ring"][2],k=k,probe_count=len(rows),graph_width=k+1,
            actual_tokens=sum(r["actual_n"] for r in rows), reference_tokens=sum(r["ref_n"] for r in rows),
            mean_wall_ms=mean(times),median_wall_ms=median(times),min_wall_ms=min(times),max_wall_ms=max(times),
            total_wall_ns=sum(r["wall_ns"] for r in rows),
            exact_matches=sum(r["output"] == r["reference_output"] for r in rows),
            accepted_count_matches=sum(r["accepted"] == r["reference_accepted"] for r in rows),
            first_fork=min((r["first_fork"] for r in rows if r["first_fork"] is not None),default=None),
            repeat_output_stable=len({tuple(r["output"]) for r in rows}) == 1,
        )


def tokens_time(rounds,count_field):
    return sum(r[count_field] for r in rounds),sum(r["wall_ns"] for r in rounds)/1e9


def ratio(entry):
    return entry[0]/entry[1]


def oracle(matrix):
    """Maximize sum(tokens) / sum(seconds), including different round lengths."""
    candidate = max(
        ratio((sum(r[k][0] for r in matrix),sum(r[k][1] for r in matrix)))
        for k in DEPTHS
    )
    for _ in range(80):
        choices = [max(DEPTHS,key=lambda k:(row[k][0]-candidate*row[k][1],-k)) for row in matrix]
        ratio_now = ratio(evaluate(matrix,choices))
        if abs(candidate-ratio_now) < 1e-10:
            return choices,ratio_now
        candidate = ratio_now
    raise RuntimeError("ratio maximization did not converge")


def evaluate(matrix,choices):
    assert len(matrix) == len(choices)
    entries = [row[k] for row,k in zip(matrix,choices)]
    return sum(x[0] for x in entries),sum(x[1] for x in entries)


def table_rows(matrix):
    return {k:evaluate(matrix,[k]*len(matrix)) for k in DEPTHS}


def by_request_matrix(matrix,prompts):
    buckets = defaultdict(list)
    assert len(matrix) == len(prompts)
    for row,prompt in zip(matrix,prompts):
        buckets[prompt].append(row)
    return [table_rows(rows) for rows in buckets.values()]


def metrics(row):
    n,sec = row
    return dict(tokens=n,wall_seconds=sec,tok_s=ratio(row),ms_per_token=1000*sec/n)


def pct(new,old):
    return 100*(new/old-1)


def matrix_for(samples,count_field,exclude=(),only=None):
    return [{k:tokens_time([x for x in by_depth[k] if x["repeat"] not in exclude
                            and (only is None or x["repeat"] == only)], count_field)
             for k in DEPTHS} for by_depth in samples]


def request_reversal(samples):
    by_prompt = defaultdict(set)
    certain = defaultdict(set)
    for s in samples:
        ident = s[3][0]["prompt_key"]
        scores = {k:ratio(tokens_time(rows,"ref_n")) for k,rows in s.items()}
        low = max(scores[k] for k in (3,4))
        high = max(scores[k] for k in (5,6,7))
        by_prompt[ident].add("low" if low > high else "high")
        signs = []
        for rep in range(3):
            scores = {k:ratio(tokens_time([r for r in rows if r["repeat"]==rep],"ref_n"))
                      for k,rows in s.items()}
            lo = max(scores[k] for k in (3,4))
            hi = max(scores[k] for k in (5,6,7))
            signs.append("low" if lo > hi*1.01 else ("high" if hi > lo*1.01 else "near"))
        if len(set(signs)) == 1 and signs[0] != "near":
            certain[ident].add(signs[0])
    return dict(prompts=len(by_prompt),within=sum(len(x)>1 for x in by_prompt.values()),
                within_stable_gt_1pct=sum(len(x)>1 for x in certain.values()),
                only_low=sum(x=={"low"} for x in by_prompt.values()),
                only_high=sum(x=={"high"} for x in by_prompt.values()))


def depth_changes(samples):
    answer = []
    for k in (4,5,6):
        pairs = [(s[k],s[k+1]) for s in samples]
        deltas = [sum(r["ref_n"] for r in b)-sum(r["ref_n"] for r in a) for a,b in pairs]
        actual_deltas = [sum(r["actual_n"] for r in b)-sum(r["actual_n"] for r in a) for a,b in pairs]
        seconds = [
            (sum(x["wall_ns"] for x in s[k+1])-sum(x["wall_ns"] for x in s[k]))/len(s[k])/1e6
            for s in samples
        ]
        faster = sum(ratio(tokens_time(s[k+1],"ref_n")) > ratio(tokens_time(s[k],"ref_n")) for s in samples)
        common = [delta for delta,(a,b) in zip(deltas,pairs)
                  if all(x["candidates"] == y["candidates"][:k+1] for x,y in zip(a,b))]
        answer.append(dict(
            old=k,new=k+1,prefixes=len(samples),added_mean_ms=mean(seconds),
            added_median_ms=median(seconds),reference_more=sum(x>0 for x in deltas),
            reference_same=deltas.count(0),reference_less=sum(x<0 for x in deltas),
            actual_more=sum(x>0 for x in actual_deltas),actual_same=actual_deltas.count(0),
            actual_less=sum(x<0 for x in actual_deltas),
            new_draft_accepted=sum(all(r["reference_accepted"]>=k+1 for r in b) for _,b in pairs),
            same_candidate_prefix=len(common),more_given_same_prefix=sum(x>0 for x in common),
            reference_faster=faster,
        ))
    return answer


def point_summary(samples,count_field):
    matrix = matrix_for(samples,count_field)
    fixed = table_rows(matrix)
    winner = max(DEPTHS,key=lambda k:ratio(fixed[k]))
    rates = sorted((ratio(v),k) for k,v in fixed.items())
    choices, ore = oracle(matrix)
    prompts = [s[3][0]["prompt_key"] for s in samples]
    _,req_rate = oracle(by_request_matrix(matrix,prompts))
    repeats = []
    for rep in range(3):
        run_matrix = matrix_for(samples,count_field,only=rep)
        run_fixed = table_rows(run_matrix)
        train_matrix = matrix_for(samples,count_field,exclude=(rep,))
        train_choice,_ = oracle(train_matrix)
        _,test_oracle = oracle(run_matrix)
        repeats.append(dict(
            repeat=rep,fixed={k:ratio(v) for k,v in run_fixed.items()},
            winner=max(DEPTHS,key=lambda k:ratio(run_fixed[k])),optimistic_tok_s=test_oracle,
            optimizer_from_other_reps_tok_s=ratio(evaluate(run_matrix,train_choice)),
            optimizer_from_other_reps_vs_best_pct=pct(
                ratio(evaluate(run_matrix,train_choice)),max(map(ratio,run_fixed.values()))),
        ))
    holdings = defaultdict(list)
    for i,name in enumerate(prompts):
        holdings[name].append(i)
    sensitivity = []
    for name,idx in holdings.items():
        keep = [m for i,m in enumerate(matrix) if prompts[i] != name]
        if keep:
            _,o = oracle(keep)
            sensitivity.append(pct(o,max(map(ratio,table_rows(keep).values()))))
    pgains = [pct(ratio(evaluate([matrix[i] for i in idx],[choices[i] for i in idx])),
                  ratio(evaluate([matrix[i] for i in idx],[winner]*len(idx)))) for idx in holdings.values()]
    return dict(
        prefixes=len(samples),prompts=len(holdings),fixed={k:metrics(v) for k,v in fixed.items()},
        winner=winner,runner_up=rates[-2][1],fixed_over_second_pct=pct(rates[-1][0],rates[-2][0]),
        oracle=metrics(evaluate(matrix,choices)),oracle_lift_pct=pct(ore,ratio(fixed[winner])),
        oracle_counts=dict(Counter(choices)),request_oracle_tok_s=req_rate,
        request_oracle_pct=pct(req_rate,ratio(fixed[winner])),
        repeat_rates=repeats,prompt_gains_vs_global_fixed=pgains,
        leave_one_prompt_out=(min(sensitivity),max(sensitivity)) if sensitivity else None,
    ),choices


def prompt_bootstrap(samples, n=1000):
    matrix = matrix_for(samples,"actual_n")
    by_prompt = by_request_matrix(matrix,[x[3][0]["prompt_key"] for x in samples])
    cohorts = defaultdict(list)
    for s,row in zip(samples,matrix):
        cohorts[s[3][0]["prompt_key"]].append(row)
    base = table_rows(matrix)
    winner,runnerup = sorted(DEPTHS,key=lambda k:ratio(base[k]),reverse=True)[:2]
    jitter = Random(20261212)
    best_gap = []
    oracle_lift = []
    block_rows = list(cohorts.values())
    for _ in range(n):
        draw = jitter.choices(range(len(cohorts)), k=len(cohorts))
        fixed = table_rows([by_prompt[i] for i in draw])
        best_gap.append(pct(ratio(fixed[winner]),ratio(fixed[runnerup])))
        _,best = oracle([row for i in draw for row in block_rows[i]])
        oracle_lift.append(pct(best,max(map(ratio,fixed.values()))))

    def band(values):
        values.sort()
        return values[int(.025*n)],values[int(.975*n)-1]

    return dict(draws=n,best_vs_runner_up_pct=band(best_gap),oracle_lift_pct=band(oracle_lift))


def summarize(plan, run, out):
    rounds = flatten(run,plan)
    if not rounds:
        raise ValueError("no independently validated prompt receipts")
    out.mkdir(parents=True,exist_ok=True)
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rounds:
        grouped[(r["group"],r["prompt_key"],r["position"])][r["k"]].append(r)
    subset_results = {}
    choices_csv = []
    for d in DATASETS:
        all_samples = [s for (group,_,_),s in grouped.items() if group == d]
        exact = [s for s in all_samples if all(has_exact_agreement(x) for x in s.values())]
        interior = [s for s in all_samples if not s[3][0]["region"].startswith("edge")]
        subsets = dict(all=all_samples,interior=interior,
                       interior_exact=[s for s in interior if s in exact],
                       all_exact=exact,edges=[s for s in all_samples if s not in interior])
        summary = {}
        for key,samples in subsets.items():
            if not samples:
                continue
            actual,chosen = point_summary(samples,"actual_n")
            ref,ref_chosen = point_summary(samples,"ref_n")
            comparisons = {}
            for k in DEPTHS:
                rows = [r for s in samples for r in s[k]]
                mismatches = [r for r in rows if r["first_fork"] is not None]
                comparisons[k] = dict(timings=len(rows),effective_mismatches=len(mismatches),
                                      raw_accepted_mismatches=sum(r["accepted"]!=r["reference_accepted"] for r in rows),
                                      first_token_forks=sum(r["first_fork"]==1 for r in mismatches))
            summary[key] = dict(actual=actual,reference=ref,reversal=request_reversal(samples),
                                depth_changes=depth_changes(samples),actual_vs_reference=comparisons)
            if key == "interior":
                summary[key]["prompt_bootstrap"] = prompt_bootstrap(samples)
            for sample,k,rk in zip(samples,chosen,ref_chosen):
                p = sample[3][0]
                choices_csv.append(dict(group=d,subset=key,prompt_id=p["prompt_id"],
                                        position=p["position"],region=p["region"],actual_k=k,reference_k=rk))
        subset_results[d] = summary
    save_csv(out/"rounds.csv",[{k:json.dumps(v,separators=(",",":")) if isinstance(v,(list,dict)) else v
                                for k,v in row.items()} for row in rounds])
    save_csv(out/"paired.csv",list(paired_summary(rounds)))
    save_csv(out/"oracle.csv",choices_csv)
    data = dict(
        run=str(run),prompts=len({r["prompt_key"] for r in rounds}),positions=len(grouped),timings=len(rounds),
        expected_prompts=len(plan["prompts"]),expected_positions=sum(len(p["samples"]) for p in plan["prompts"]),
        by_length=subset_results,
    )
    (out/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--run",default="formal")
    args = p.parse_args()
    result = summarize(read(args.root/"plan.json"),args.root/"results"/args.run,args.root/f"analysis-{args.run}")
    print(result["prompts"],result["positions"],result["timings"])
