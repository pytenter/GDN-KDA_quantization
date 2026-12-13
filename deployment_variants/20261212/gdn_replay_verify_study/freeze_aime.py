"""Extract the two original prompt token arrays without retokenizing."""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
from pathlib import Path


PROTOCOL_SHA = "5c3ba4abedf8f060f65b4c2b5627db6aa1f4268761645833c609b5059f16c152"
PROMPT_SHA = "b1d616f3bcc8f64b69770fdd333684321cee6463ff2db2755deaca147187eff4"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = args.protocol.read_bytes()
    assert sha256(payload).hexdigest() == PROTOCOL_SHA
    protocol = json.loads(payload)

    def record(name):
        item = protocol["cases"][name]
        ids = item["ids"]
        historical = sha256(array("q", ids).tobytes()).hexdigest()
        assert historical == item["prompt_sha"]
        return dict(id=name, input_ids=ids, prompt_tokens=len(ids), historical_prompt_sha256_int64le=historical,
                    input_sha256_uint32le=sha256(array("I", ids).tobytes()).hexdigest())

    case = record("aime26_30")
    assert case["historical_prompt_sha256_int64le"] == PROMPT_SHA and case["prompt_tokens"] == 178
    model = json.loads((args.model / "config.json").read_text())
    tok = json.loads((args.model / "tokenizer_config.json").read_text())
    added = {value["content"]: int(key) for key, value in tok["added_tokens_decoder"].items()}
    eos = model["text_config"]["eos_token_id"]
    stops = sorted({eos, added[tok["eos_token"]]})
    assert stops == [248044, 248046]
    fixture = dict(dataset="AIME26 Canonical30", split="question 30", revision=PROTOCOL_SHA,
                   stop_token_ids=stops, cases=[case], warm=[record("aime26_01")],
                   historical_sampler=protocol["sampler"])
    args.output.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n")
    args.output.with_suffix(".sha256").write_text(sha256(args.output.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    main()
