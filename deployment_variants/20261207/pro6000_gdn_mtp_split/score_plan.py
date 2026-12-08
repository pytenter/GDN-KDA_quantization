"""Score proposal branches only on causally matching target prefixes."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from runner import key, rows, write_rows


def read(path):
    return json.loads(path.read_bytes())


def add_positions(root, proposal):
    history = proposal["history"]
    native_or_swap = "native" if history == proposal["h"] else "swap"
    label = ("common_" if proposal["position_policy"] == "common" and history == "lq" else "") + native_or_swap
    record = (label, proposal["request_id"], proposal["generated_tokens"])
    observed = root[history][record]
    proposal["positions_sha256"] = observed["positions_sha256"]
    proposal["last_refresh"] = observed["applied_latest_refresh"]["history_tokens"]
    proposal["refresh_source"] = observed["applied_latest_refresh"]["source"]
    return proposal


def tape(run, strategy):
    proposals = []
    selection = {}
    for mode in ("fp", "lq"):
        branch_dir = run / f"{strategy}-{mode}-branch"
        captured_dir = run / f"{strategy}-{mode}-capture"
        if strategy == "F":
            s = read(branch_dir / "selection.json")["records"]
            selection[mode] = {(r["branch"], r["request_id"], r["generated_prefix"]): r
                               for r in s if "generated_prefix" in r}
        orig = {key(r): r["proposed"] for r in rows(captured_dir / "acceptance.jsonl")}
        branch = rows(branch_dir / "proposals.jsonl")
        native = {key(r): r["proposed"] for r in branch
                  if r["h"] == mode and r["position_policy"] == "native"}
        assert native == orig, (strategy, mode, "Native shadow verification failed")
        assert len([r for r in branch if r["position_policy"] == "native"]) == 2 * len(orig)
        proposals.extend(branch)
    if strategy == "F":
        common_lq = {key(r) for r in proposals if r["history"] == "lq" and r["position_policy"] == "common"}
        proposals.extend(dict(r, position_policy="common") for r in proposals[:]
                         if r["history"] == "fp" and key(r) in common_lq)
        proposals = [add_positions(selection, p) for p in proposals]
    assert len({(key(p), p["h"], p["history"], p["position_policy"]) for p in proposals}) == len(proposals)
    if strategy == "F":
        by_position = defaultdict(set)
        for p in proposals:
            if p["position_policy"] == "common":
                by_position[key(p)].add(p["positions_sha256"])
        assert all(len(v) == 1 for v in by_position.values())
    return proposals


class Oracle:
    """Map each tested conditional prefix to the target's observed top token."""

    def __init__(self, direct):
        self.values = defaultdict(dict)
        self.direct = {}
        self.hashes = {}
        for row in direct:
            path = tuple(row["proposed"])
            k = key(row)
            assert self.hashes.setdefault(k, row["prefix_sha256"]) == row["prefix_sha256"], k
            prior = self.direct.get((k, path))
            if prior is not None:
                assert prior["accepted"] == row["accepted"]
                assert prior["target_top1"] == row["target_top1"]
            self.direct[k, path] = row
            for pos, (token, margin) in enumerate(zip(row["target_top1"], row["target_top1_margin"], strict=True)):
                branch = path[:pos]
                previous = self.values[k].get(branch)
                if previous is not None and previous[0] != token:
                    raise ValueError(f"Inconsistent target top-1 for {k} at {branch}")
                self.values[k][branch] = token, margin

    def score(self, proposal):
        k, path = key(proposal), tuple(proposal["proposed"])
        if k in self.hashes:
            assert proposal["prefix_sha256"] == self.hashes[k], k
        direct = self.direct.get((k, path))
        if direct is not None:
            assert proposal["prefix_sha256"] == direct["prefix_sha256"]
            return dict(proposal, target=direct["target"], verification="direct",
                        **{name: direct[name] for name in ("accepted", "target_top1",
                           "target_top1_margin", "target_minus_proposed")})
        top, margins = [], []
        accepted = 0
        for pos, guess in enumerate(path):
            row = self.values[k].get(path[:pos])
            if row is None:
                return None
            token, margin = row
            top.append(token)
            margins.append(margin)
            if guess != token:
                break
            accepted += 1
        return dict(proposal, verification="causal", accepted=accepted, target_top1=top,
                    target_top1_margin=margins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--strategy", choices=("B", "F"), required=True)
    p.add_argument("--target", choices=("fp", "lq"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--request-audit", action="store_true")
    p.add_argument("--direct", action="append", type=Path, default=[])
    args = p.parse_args()
    run, strategy, target = args.run, args.strategy, args.target
    native = rows(run / f"{strategy}-{target}-capture" / "acceptance.jsonl")
    sources = native[:]
    if strategy == "B":
        current = {key(row): row for row in native}
        for mode in ("fp", "lq"):
            old = rows(args.prior / f"{target}-{mode}" / "acceptance.jsonl")
            if target == mode:
                for row in old:
                    compare = current[key(row)]
                    for name in ("prefix_sha256", "proposed", "target_top1", "accepted"):
                        assert row[name] == compare[name], (key(row), name, strategy, target)
            sources.extend(old)
    for path in args.direct:
        sources.extend(rows(path))
    assert all(r["target"] == target for r in sources)
    oracle = Oracle(sources)

    needs = {}
    audit_groups = defaultdict(list)
    result = []
    candidate_tape = tape(run, strategy)
    for proposal in candidate_tape:
        proposal["target"] = target
        k = key(proposal)
        answer = oracle.score(proposal)
        if answer is None:
            needs.setdefault(k, proposal)
        else:
            result.append(answer)
            if answer["verification"] == "causal":
                phase = (answer["generated_tokens"] - 1) % 16
                group = (answer["position_policy"], answer["h"], answer["history"],
                         "reaches_w16" if phase >= 12 else "ordinary",
                         answer["accepted"] == 0)
                audit_groups[group].append(answer)

    audits = []
    if args.request_audit:
        for _, group in sorted(audit_groups.items()):
            for answer in group:
                k = key(answer)
                if k not in needs:
                    needs[k] = dict(answer, audit_expected=answer["accepted"])
                    audits.append(k)
                    break
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "scored.jsonl", result)
    write_rows(args.out / "plan.jsonl", needs.values())
    proof = dict(
        source_paths=[str(path) for path in args.direct], strategy=strategy,
        target=target, candidates=len(candidate_tape),
        score_counts=dict(Counter(r["verification"] for r in result)),
        new_target_calls=len(needs), audits=audits,
    )
    (args.out / "plan-proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    main()
