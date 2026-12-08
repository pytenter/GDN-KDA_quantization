# Model-level greedy replay comparison

Run the existing vLLM driver with its diagnostic logprobs for the same two
requests and context on one GPU. Use new output folders for every run. The
example covers Qwen and the complete draft history. For Ling, change
`--model gdn` to `--model kda` in both GPU invocations. Use `--strategy F` for
the sparse candidate after its path qualification.

```bash
python measure.py --model gdn --precision lq --strategy A --length 4096 --batch 2 \
  --repeat 1 --diagnostic --out "$work/diag-gdn-lq-a"
python measure.py --model gdn --precision lq --strategy B --length 4096 --batch 2 \
  --repeat 1 --diagnostic --out "$work/diag-gdn-lq-b"
python3 check_engine_replay.py --ordinary "$work/diag-gdn-lq-a" \
  --speculative "$work/diag-gdn-lq-b" --out "$work/diag-gdn-paired.json"
```

The last command runs on the CPU with the standard library. It checks the
ordered input hashes, model and adapter identities, timing token hashes,
actual batch, and active author step/flush traces. It requires W16 counter
resets in each path and all four verify positions in the speculative trace.
Add `--require-equal` for strict greedy-prefix agreement and some positive
overlap between both timing windows for every request. An optional
`--max-absolute-logprob-error` argument gates on the maximum raw logprob error
among shared candidate IDs inside the overlap. Supply the threshold explicitly.
With a gate, the checker writes the comparison before returning nonzero.

A speculative request usually emits more tokens in 64 rounds, so the common
observed prefix goes to the shortest emitted length or the first divergent
token. The report includes emitted-token and shared-support raw logprob
errors. The timed subset includes positions inside both runs' timing windows.
The first divergence records both emitted IDs and their recorded distributions
at the same preceding prefix. Nothing after that offset enters error metrics.

The vLLM 0.30.0 V1 sampler defaults to raw target log probabilities.
`logprobs=5` reports the target top five plus the emitted token when it is
outside that set. The speculative rejection sampler uses the target
verification logits and target bonus logits and removes rejected placeholders
from the surfaced output. The checker aligns by emitted token offset, since
one speculative round can emit multiple tokens. These sparse distributions
support comparison only for IDs present in both runs. See
`vllm/v1/sample/sampler.py`, `vllm/v1/sample/rejection_sampler.py`, and
`vllm/v1/engine/logprobs.py` in the pinned wheel for the exact behavior.

This engine check complements the packed-state tensor replay in
`qualify_gdn_verify.py`. Diagnostic runs enable logprob collection and
trace logging. They provide path and numerical evidence, and formal
throughput uses separate timed runs.
