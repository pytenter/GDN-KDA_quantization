"""Retokenize archived inputs with their historical template and pin all 16 hashes."""
from array import array
from hashlib import sha256
from pathlib import Path
import json
import sys

from transformers import AutoTokenizer

root, archive, model = map(Path, sys.argv[1:])
assert sys.byteorder == "little" and array("I").itemsize == 4
load = lambda p: json.loads(p.read_bytes())
fixed, dataset, protocol = [load(root/f) for f in ("fixed_prompts.json","dataset.json","historical_protocol.json")]
assert fixed["revision"] == dataset["revision"] == protocol["dataset"]["revision"]
assert fixed["ids"] == dataset["initial"] == protocol["dataset"]["initial"]
assert dataset["warm_prompt"] == protocol["dataset"]["warm_prompt"]
assert len(fixed["ids"]) == len(set(fixed["ids"])) == 16
ids = fixed["ids"] + [dataset["warm_prompt"]]
tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
wanted = {}
with archive.open() as stream:
    for line in stream:
        row = json.loads(line)
        case = row["question_id"]
        if case in ids:
            assert case not in wanted and len(row["turns"]) == 1
            wanted[case] = row["turns"][0]
assert set(wanted) == set(ids)
bundle = root/"tokens"
bundle.mkdir(exist_ok=True)
receipt = {}
for case in ids:
    prompt = tok.apply_chat_template([dict(role="user",content=wanted[case])],
          add_generation_prompt=True,enable_thinking=False,tokenize=False)
    tokens = tok(prompt,add_special_tokens=False).input_ids
    payload = array("I",tokens).tobytes()
    evidence = dict(prompt_tokens=len(tokens),input_sha256_uint32le=sha256(payload).hexdigest())
    if case in fixed["input_tokens"]:
        original = fixed["input_tokens"][case]
        assert (evidence["prompt_tokens"],evidence["input_sha256_uint32le"]) == (original["pad"],original["sha256"]),case
    (bundle/f"{case}.u32").write_bytes(payload)
    receipt[case] = evidence
(root/"input_manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("16 historical inputs and one warmup tokenized and hash-checked.")
