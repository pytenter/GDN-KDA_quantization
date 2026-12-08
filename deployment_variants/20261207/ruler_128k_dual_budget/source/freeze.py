"""Validate the shared RULER task set before any formal scoring."""
from common import CAP, CAPACITY, CORE, MODELS, ROOT, SCORE_SHA, UPSTREAM, dataset, hash_file, input_ids, load, save

def main():
    config = load(ROOT / "config.json")
    by_model = {}
    values = {}
    for model in MODELS:
        directory, _, cases = dataset(model)
        for ident, row in cases.items():
            input_ids(directory, row)
            key = (row["answer_prefix"], row["outputs"])
            if ident in values:
                assert values[ident] == key, ident
            values[ident] = key
        by_model[model] = hash_file(directory / "manifest.json")
    protocol = dict(upstream_commit=UPSTREAM, data_seed=42, task="niah_multivalue",
                    inputs=by_model, context_total=CAPACITY, max_new_tokens=CAP,
                    sampling=CORE, metric_sha256=SCORE_SHA, planned=1600,
                    case_order=list(values), config=config, origin_policy="new formal on the assigned card; historical separate")
    path = ROOT / "protocol.json"
    if path.exists():
        assert load(path) == protocol
    else:
        save(path, protocol)
    print(f"Frozen paired RULER inputs: {len(values)} questions; protocol SHA256 {hash_file(path)}")

if __name__ == "__main__":
    main()
